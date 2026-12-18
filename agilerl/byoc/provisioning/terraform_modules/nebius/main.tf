terraform {
  required_version = ">= 1.10.0"

  required_providers {
    nebius = {
      source  = "nebius/nebius"
      version = ">= 0.6.8"
    }
    tls = {
      source  = "hashicorp/tls"
      version = ">= 4.0.0"
    }
  }
}

locals {
  project_id = (
    var.project_id != ""
    ? var.project_id
    : one(nebius_iam_v2_project.arena[*].id)
  )
  storage_project_id = (
    var.storage_project_id != ""
    ? var.storage_project_id
    : one(nebius_iam_v2_project.storage[*].id)
  )
  subnet_id = (
    var.subnet_id != ""
    ? var.subnet_id
    : one(nebius_vpc_v1_subnet.arena[*].id)
  )
  # Buckets are reachable only at storage.<region>.nebius.cloud.
  storage_region = var.storage_region != "" ? var.storage_region : var.region
  cluster_service_account_id = (
    var.service_account_id != ""
    ? var.service_account_id
    : one(nebius_iam_v1_service_account.arena[*].id)
  )
}

# Compute project: VPC, subnet, Kubernetes, and the shared filesystem.
resource "nebius_iam_v2_project" "arena" {
  count     = var.project_id == "" ? 1 : 0
  parent_id = var.tenant_id
  name      = var.cluster_name
  region    = var.region
}

# Storage project: experiment bucket, storage IAM, and the CLI Terraform state
# bucket. Cluster destroy keeps it so experiment data outlives the compute project.
resource "nebius_iam_v2_project" "storage" {
  count     = var.storage_project_id == "" ? 1 : 0
  parent_id = var.tenant_id
  name      = "${var.cluster_name}-storage"
  region    = local.storage_region
}

resource "nebius_vpc_v1_network" "arena" {
  count     = var.subnet_id == "" ? 1 : 0
  parent_id = local.project_id
  name      = "${var.cluster_name}-network"
}

resource "nebius_vpc_v1_subnet" "arena" {
  count      = var.subnet_id == "" ? 1 : 0
  parent_id  = local.project_id
  name       = "${var.cluster_name}-subnet"
  network_id = one(nebius_vpc_v1_network.arena[*].id)

  ipv4_private_pools = {
    use_network_pools = true
  }
}

data "nebius_iam_v1_group" "admins" {
  count     = var.service_account_id == "" ? 1 : 0
  name      = "admins"
  parent_id = var.tenant_id
}

resource "nebius_iam_v1_service_account" "arena" {
  count       = var.service_account_id == "" ? 1 : 0
  parent_id   = local.project_id
  name        = "arena"
  description = "Arena Kubernetes cluster service account"
}

resource "nebius_iam_v1_group_membership" "arena_admin" {
  count     = var.service_account_id == "" ? 1 : 0
  parent_id = data.nebius_iam_v1_group.admins[0].id
  member_id = nebius_iam_v1_service_account.arena[0].id
}

# Nebius stores the public key. The private key stays in Terraform state.
resource "tls_private_key" "arena" {
  count     = var.service_account_id == "" ? 1 : 0
  algorithm = "RSA"
  rsa_bits  = 4096
}

resource "nebius_iam_v1_auth_public_key" "arena" {
  count     = var.service_account_id == "" ? 1 : 0
  parent_id = local.project_id

  account = {
    service_account = {
      id = nebius_iam_v1_service_account.arena[0].id
    }
  }

  data = tls_private_key.arena[0].public_key_pem
}

resource "nebius_iam_v1_service_account" "storage" {
  parent_id   = local.storage_project_id
  name        = "${var.cluster_name}-storage"
  description = "Arena object storage service account"
}

resource "nebius_iam_v2_access_key" "storage" {
  parent_id   = local.storage_project_id
  name        = "${var.cluster_name}-storage"
  description = "Arena object storage access key"

  account = {
    service_account = {
      id = nebius_iam_v1_service_account.storage.id
    }
  }

  # INLINE returns the secret in the API response so Terraform can output it.
  secret_delivery_mode = "INLINE"
}

resource "nebius_iam_v1_group" "storage_editors" {
  parent_id = var.tenant_id
  name      = "${var.cluster_name}-storage-editors"
}

resource "nebius_iam_v1_group_membership" "storage_editor" {
  parent_id = nebius_iam_v1_group.storage_editors.id
  member_id = nebius_iam_v1_service_account.storage.id
}

# The provisioner grants this group access to its own catalog buckets.
resource "nebius_iam_v1_service_account" "catalog" {
  parent_id   = local.project_id
  name        = "${var.cluster_name}-catalog"
  description = "Arena catalog build service account"
}

resource "nebius_iam_v2_access_key" "catalog" {
  parent_id   = local.project_id
  name        = "${var.cluster_name}-catalog"
  description = "Arena catalog build access key"

  account = {
    service_account = {
      id = nebius_iam_v1_service_account.catalog.id
    }
  }

  secret_delivery_mode = "INLINE"
}

resource "nebius_iam_v1_group" "catalog_editors" {
  parent_id = var.tenant_id
  name      = "${var.cluster_name}-catalog-editors"
}

resource "nebius_iam_v1_group_membership" "catalog_editor" {
  parent_id = nebius_iam_v1_group.catalog_editors.id
  member_id = nebius_iam_v1_service_account.catalog.id
}

# Experiment data, metrics, and checkpoints. Cluster destroy does not delete
# this bucket unless the CLI is passed --delete-storage.
resource "nebius_storage_v1_bucket" "arena_data" {
  parent_id             = local.storage_project_id
  name                  = var.storage_bucket_name
  default_storage_class = "STANDARD"
  versioning_policy     = "DISABLED"
  max_size_bytes        = var.object_storage_size_gib * 1024 * 1024 * 1024

  # Parts of an upload cut short are aborted after 7 days, the same on every cloud.
  lifecycle_configuration = {
    rules = [
      {
        id     = "abort-incomplete-multipart-uploads"
        status = "ENABLED"
        abort_incomplete_multipart_upload = {
          days_after_initiation = 7
        }
      }
    ]
  }

  bucket_policy = {
    rules = [{
      paths    = ["*"]
      roles    = ["storage.editor"]
      group_id = nebius_iam_v1_group.storage_editors.id
    }]
  }
}

resource "nebius_compute_v1_filesystem" "shared" {
  count            = var.provision_shared_filesystem ? 1 : 0
  name             = "${var.cluster_name}-shared"
  parent_id        = local.project_id
  type             = var.filesystem_type
  size_gibibytes   = var.filesystem_size_gib
  block_size_bytes = 4096
}

resource "nebius_mk8s_v1_cluster" "arena" {
  name      = var.cluster_name
  parent_id = local.project_id

  control_plane = {
    endpoints = {
      public_endpoint = {}
    }
    version           = var.kubernetes_version
    subnet_id         = local.subnet_id
    etcd_cluster_size = var.etcd_cluster_size
  }
}

resource "nebius_mk8s_v1_node_group" "arena" {
  name      = "arena"
  parent_id = nebius_mk8s_v1_cluster.arena.id
  autoscaling = {
    min_node_count = var.arena_min_node_count
    max_node_count = var.arena_max_node_count
  }
  depends_on = [nebius_iam_v1_group_membership.arena_admin]

  template = {
    # The system pool label every Arena cluster's system nodes carry, as on
    # AWS and GCP. Nebius applies a template change by replacing the group's
    # nodes one at a time.
    metadata = {
      labels = { "arena.agilerl.com/pool" = "system" }
    }
    service_account_id = local.cluster_service_account_id
    resources = {
      platform = var.arena_platform
      preset   = var.arena_preset
    }
    filesystems = var.provision_shared_filesystem ? [{
      attach_mode = "READ_WRITE"
      mount_tag   = var.filesystem_mount_tag
      existing_filesystem = {
        id = nebius_compute_v1_filesystem.shared[0].id
      }
    }] : []
  }
}

# The edge node: Traefik takes ports 80 and 443 by hostPort and the operator
# publishes the node's public address as the cluster's DNS. The taint keeps
# other pods off. With a public IPv4 the node skips the network's default
# security group: it gets mk8s's node security group and one that admits only
# 443, and 80 for the https redirect, from outside the cluster.
data "nebius_vpc_v1_subnet" "edge" {
  count = var.edge_node ? 1 : 0
  id    = local.subnet_id
}

data "nebius_vpc_v1_security_group" "nodes" {
  count     = var.edge_node ? 1 : 0
  parent_id = local.project_id
  name      = "${nebius_mk8s_v1_cluster.arena.id}-node-groups-system"
}

resource "nebius_vpc_v1_security_group" "edge" {
  count      = var.edge_node ? 1 : 0
  parent_id  = local.project_id
  name       = "${var.cluster_name}-edge"
  network_id = data.nebius_vpc_v1_subnet.edge[0].network_id
}

resource "nebius_vpc_v1_security_rule" "edge_https" {
  count     = var.edge_node ? 1 : 0
  parent_id = nebius_vpc_v1_security_group.edge[0].id
  name      = "${var.cluster_name}-edge-https"
  access    = "ALLOW"
  protocol  = "TCP"
  type      = "STATEFUL"
  ingress = {
    source_cidrs      = var.edge_source_ranges
    destination_ports = [80, 443]
  }
}

resource "nebius_vpc_v1_security_rule" "edge_egress" {
  count     = var.edge_node ? 1 : 0
  parent_id = nebius_vpc_v1_security_group.edge[0].id
  name      = "${var.cluster_name}-edge-egress"
  access    = "ALLOW"
  protocol  = "ANY"
  type      = "STATEFUL"
  egress    = {}
}

resource "nebius_mk8s_v1_node_group" "edge" {
  count     = var.edge_node ? 1 : 0
  name      = "edge"
  parent_id = nebius_mk8s_v1_cluster.arena.id
  autoscaling = {
    min_node_count = 1
    max_node_count = 1
  }

  template = {
    metadata = {
      labels = {
        "arena.agilerl.com/pool" = "edge"
        "arena.agilerl.com/role" = "edge"
      }
    }
    service_account_id = local.cluster_service_account_id
    resources = {
      platform = var.edge_platform
      preset   = var.edge_preset
    }
    taints = [{
      key    = "arena.agilerl.com/pool"
      value  = "edge"
      effect = "NO_SCHEDULE"
    }]
    network_interfaces = [{
      subnet_id         = local.subnet_id
      public_ip_address = {}
      security_groups = [
        { id = data.nebius_vpc_v1_security_group.nodes[0].id },
        { id = nebius_vpc_v1_security_group.edge[0].id },
      ]
    }]
  }

  # The node boots with its security rules in place.
  depends_on = [
    nebius_iam_v1_group_membership.arena_admin,
    nebius_vpc_v1_security_rule.edge_https,
    nebius_vpc_v1_security_rule.edge_egress,
  ]
}

resource "nebius_mk8s_v1_node_group" "worker" {
  for_each = { for worker in var.workers : worker.name => worker }

  name      = each.value.name
  parent_id = nebius_mk8s_v1_cluster.arena.id
  autoscaling = {
    min_node_count = each.value.min_node_count
    max_node_count = each.value.max_node_count
  }
  depends_on = [nebius_iam_v1_group_membership.arena_admin]

  template = {
    service_account_id = local.cluster_service_account_id
    resources = {
      platform = each.value.platform
      preset   = each.value.preset
    }
    gpu_settings = {
      drivers_preset = each.value.gpu_drivers_preset
    }
    taints = [{
      key    = "nvidia.com/gpu"
      value  = "true"
      effect = "NO_SCHEDULE"
    }]
    filesystems = var.provision_shared_filesystem ? [{
      attach_mode = "READ_WRITE"
      mount_tag   = var.filesystem_mount_tag
      existing_filesystem = {
        id = nebius_compute_v1_filesystem.shared[0].id
      }
    }] : []
  }
}
