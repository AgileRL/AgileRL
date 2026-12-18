# An Arena cluster in the customer's GCP project, the same shape as Arena's
# own GCP agent host: a small private GKE cluster runs the Arena operator and
# its provisioner, and the provisioner creates a VM per job in the job
# subnets. Job VMs reach the operator's jobs WireGuard interface through an
# internal load balancer in the same VPC, and the provisioner SSHes to them
# from the host's pods. One edge node, the only one with a public address,
# serves the org's deployments; a cluster that only trains has none.
#
# The provisioner acts as its own service account through Workload Identity.
# It may create and delete only VMs, disks, reservations, images and firewall
# rules whose names start with its name prefix (name_prefix), which Arena
# names for the cluster, and the Cloud Routers of the job regions other than
# the home region. It attaches VMs only to the job subnets, and runs them
# only as the job service account, which writes logs and metrics and nothing
# else. Images are the catalog disks a job's head can ask for.

terraform {
  required_version = ">= 1.10.0"

  required_providers {
    google = {
      source = "hashicorp/google"
      # 6.50 has the network profile RoCE networks need.
      version = ">= 6.50, < 7.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region

  default_labels = {
    "managed-by"    = "arena"
    "arena-cluster" = var.cluster_name
  }
}

# Read once the Compute API is on, so a new project's first apply works.
data "google_compute_zones" "available" {
  region = var.region
  status = "UP"

  depends_on = [google_project_service.apis]
}

locals {
  # Service account ids stop at 30 characters, so names use the cluster
  # name's unique end.
  suffix      = substr(var.cluster_name, length(var.cluster_name) - 8, 8)
  id          = "arena-${local.suffix}"
  network_tag = "${local.id}-job"
  owned_condition = join(" || ", [
    for kind in ["instances", "disks", "reservations", "images", "firewalls"] :
    "resource.name.extract(\"/${kind}/{name}\").startsWith(\"${var.name_prefix}-\")"
  ])
  # network_cidr's first /16 holds the job subnets and its second the agent
  # host's nodes, pods and services.
  job_network_cidr   = cidrsubnet(var.network_cidr, 1, 0)
  host_network_cidr  = cidrsubnet(var.network_cidr, 1, 1)
  host_nodes_cidr    = cidrsubnet(local.host_network_cidr, 8, 0)
  host_pods_cidr     = cidrsubnet(local.host_network_cidr, 2, 1)
  host_services_cidr = cidrsubnet(local.host_network_cidr, 4, 8)
  # A /22 per job region, in list order.
  job_cidrs = { for index, region in var.regions : region => cidrsubnet(local.job_network_cidr, 6, index) }
  # The GPU data and RDMA networks below are the same in every cluster: each
  # is a VPC of its own with no route out, and RoCE networks can't be peered.
  # GPU data network i gets 10.(32+i).0.0/16, and a /22 of it per job region.
  # The provisioner finds them by name: <subnetworkPrefix>-gpu-<i> and
  # <subnetworkPrefix>-gpu-<i>-<region>.
  gpu_data_subnets = {
    for pair in setproduct(range(var.gpu_data_networks), var.regions) :
    "${pair[0]}-${pair[1]}" => {
      network = pair[0]
      region  = pair[1]
      cidr    = cidrsubnet(cidrsubnet("10.32.0.0/12", 4, pair[0]), 6, index(var.regions, pair[1]))
    }
  }
  # The RoCE network of each RDMA zone has 8 subnets, a /20 each from
  # 10.48.0.0/12, in the zone's region.
  rdma_subnets = {
    for pair in setproduct(var.rdma_zones, range(8)) :
    "${pair[0]}-${pair[1]}" => {
      zone   = pair[0]
      region = regex("^(.*)-[a-z]$", pair[0])[0]
      cidr   = cidrsubnet("10.48.0.0/12", 8, index(var.rdma_zones, pair[0]) * 8 + pair[1])
    }
  }
  # The home region's router, which Terraform keeps. The provisioner names
  # each other job region's router <id>-<region> when it opens it.
  home_router   = "${local.id}-${var.region}"
  edge_tag      = "${local.id}-edge"
  workload_pool = "${var.project_id}.svc.id.goog"
  # The chart's provisioner ServiceAccount in the operator's namespace.
  provisioner_kubernetes_account = "arena/arena-byoc-agent-provisioner"
}

resource "google_project_service" "apis" {
  for_each = toset([
    "cloudquotas.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "compute.googleapis.com",
    "container.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "storage.googleapis.com",
  ])

  service            = each.value
  disable_on_destroy = false
}

# Network: the host subnet, one job subnet per job region, and Cloud NAT in
# the home region. Only the edge pool's node has a public IP. Every other job
# region's Cloud Router and NAT is the provisioner's: it makes them when the
# region's first job lands and deletes them once the region has had no job VM
# for a while, so a cluster holds a router only where its jobs run (routers
# count against the project's ROUTERS quota).
resource "google_compute_network" "arena" {
  name                    = "${local.id}-vpc"
  auto_create_subnetworks = false
  routing_mode            = "GLOBAL"
  description             = "Arena cluster ${var.cluster_name}: agent host and job VMs"

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "host" {
  name                     = "${local.id}-host"
  region                   = var.region
  network                  = google_compute_network.arena.id
  ip_cidr_range            = local.host_nodes_cidr
  private_ip_google_access = true

  secondary_ip_range {
    range_name    = "pods"
    ip_cidr_range = local.host_pods_cidr
  }

  secondary_ip_range {
    range_name    = "services"
    ip_cidr_range = local.host_services_cidr
  }
}

resource "google_compute_subnetwork" "jobs" {
  for_each = local.job_cidrs

  name                     = "${local.id}-${each.key}"
  region                   = each.key
  network                  = google_compute_network.arena.id
  ip_cidr_range            = each.value
  private_ip_google_access = true
}

resource "google_compute_router" "home" {
  name    = local.home_router
  region  = var.region
  network = google_compute_network.arena.id
}

resource "google_compute_router_nat" "home" {
  name                               = local.home_router
  router                             = google_compute_router.home.name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"
  enable_dynamic_port_allocation     = true
  # Job VMs pull large images.
  min_ports_per_vm = 1024

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}

# Modules before 2.2.0 made a router and NAT in every job region. Terraform
# forgets them without deleting them, since jobs may be running there: the
# provisioner takes them over and deletes each once its region is idle. The
# CLI first imports the home region's into google_compute_router.home and
# google_compute_router_nat.home.
removed {
  from = google_compute_router.nat

  lifecycle {
    destroy = false
  }
}

removed {
  from = google_compute_router_nat.nat

  lifecycle {
    destroy = false
  }
}

# Job VMs talk to each other on every port (k3s, Ray, NCCL). The cluster
# serves one org; the provisioner also gives each job a network tag and a rule
# of its own, as it does on Arena's hosted clusters, which have no rule like
# this one.
resource "google_compute_firewall" "jobs_internal" {
  name        = "${local.id}-jobs-internal"
  network     = google_compute_network.arena.name
  direction   = "INGRESS"
  description = "Traffic between the cluster's job VMs"

  source_tags = [local.network_tag]
  target_tags = [local.network_tag]

  allow {
    protocol = "all"
  }
}

# GPU data networks: one VPC per extra NIC of an A3 VM, with jumbo frames.
# GPUDirect-TCPX (A3 High, 4 NICs) and TCPXO (A3 Mega, 8 NICs) need each data
# NIC in its own network. Only multi-node jobs on those machines attach them.
# Nothing else is on them, and they have no NAT or route out.
resource "google_compute_network" "gpu_data" {
  count = var.gpu_data_networks

  name                    = "${local.id}-gpu-${count.index}"
  auto_create_subnetworks = false
  mtu                     = 8244
  routing_mode            = "REGIONAL"
  description             = "Arena cluster ${var.cluster_name}: GPU data network ${count.index}"

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "gpu_data" {
  for_each = local.gpu_data_subnets

  name          = "${local.id}-gpu-${each.value.network}-${each.value.region}"
  region        = each.value.region
  network       = google_compute_network.gpu_data[each.value.network].id
  ip_cidr_range = each.value.cidr
}

resource "google_compute_firewall" "gpu_data_internal" {
  count = var.gpu_data_networks

  name        = "${local.id}-gpu-${count.index}-internal"
  network     = google_compute_network.gpu_data[count.index].name
  direction   = "INGRESS"
  description = "Traffic between the cluster's job VMs on GPU data network ${count.index}"

  source_tags = [local.network_tag]
  target_tags = [local.network_tag]

  allow {
    protocol = "all"
  }
}

# GPUDirect RDMA: A3 Ultra and A4 VMs put their 8 RDMA NICs on one RoCE
# network, which is zonal, with a subnet per NIC. Their second gVNIC is on GPU
# data network 0. RoCE networks take no firewall rules, NAT or routes.
resource "google_compute_network" "rdma" {
  for_each = toset(var.rdma_zones)

  name                    = "${local.id}-rdma-${each.key}"
  auto_create_subnetworks = false
  mtu                     = 8896
  network_profile         = "https://www.googleapis.com/compute/beta/projects/${var.project_id}/global/networkProfiles/${each.key}-vpc-roce"
  description             = "Arena cluster ${var.cluster_name}: RDMA network in ${each.key}"

  depends_on = [google_project_service.apis]
}

resource "google_compute_subnetwork" "rdma" {
  for_each = local.rdma_subnets

  name          = "${local.id}-rdma-${each.key}"
  region        = each.value.region
  network       = google_compute_network.rdma[each.value.zone].id
  ip_cidr_range = each.value.cidr
}

# The provisioner installs k3s on job VMs over SSH from the host's pods.
resource "google_compute_firewall" "host_ssh" {
  name        = "${local.id}-host-ssh"
  network     = google_compute_network.arena.name
  direction   = "INGRESS"
  description = "SSH from the provisioner's pod to the cluster's job VMs"

  source_ranges = [local.host_pods_cidr]
  target_tags   = [local.network_tag]

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}

# The agent host: a regional private GKE cluster with one node, reached
# through the control plane's DNS endpoint, which checks IAM on every call.
resource "google_service_account" "nodes" {
  account_id   = "${local.id}-nodes"
  display_name = "Arena agent host nodes (${var.cluster_name})"

  depends_on = [google_project_service.apis]
}

resource "google_project_iam_member" "nodes" {
  project = var.project_id
  role    = "roles/container.defaultNodeServiceAccount"
  member  = google_service_account.nodes.member
}

resource "google_container_cluster" "arena" {
  name     = var.cluster_name
  location = var.region

  network    = google_compute_network.arena.id
  subnetwork = google_compute_subnetwork.host.id

  remove_default_node_pool = true
  initial_node_count       = 1

  # The default pool exists until it is removed. Without this it runs as the
  # Compute Engine default service account, which hardened projects disable.
  node_config {
    service_account = google_service_account.nodes.email
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
  }
  # arena cluster destroy deletes it.
  deletion_protection = false

  networking_mode   = "VPC_NATIVE"
  datapath_provider = "ADVANCED_DATAPATH"

  ip_allocation_policy {
    cluster_secondary_range_name  = "pods"
    services_secondary_range_name = "services"
  }

  private_cluster_config {
    enable_private_nodes    = true
    enable_private_endpoint = true
  }

  control_plane_endpoints_config {
    dns_endpoint_config {
      allow_external_traffic = true
    }
  }

  master_authorized_networks_config {
    gcp_public_cidrs_access_enabled = false
  }

  workload_identity_config {
    workload_pool = local.workload_pool
  }

  release_channel {
    channel = "STABLE"
  }

  enable_shielded_nodes = true
}

# The operator, the provisioner and the jobs WireGuard interface, in one
# zone. The WireGuard container is privileged, which Autopilot does not
# allow.
resource "google_container_node_pool" "system" {
  name           = "system"
  cluster        = google_container_cluster.arena.name
  location       = var.region
  node_locations = [data.google_compute_zones.available.names[0]]

  initial_node_count = var.host_min_node_count

  autoscaling {
    min_node_count = var.host_min_node_count
    max_node_count = var.host_max_node_count
  }

  management {
    auto_repair  = true
    auto_upgrade = true
  }

  upgrade_settings {
    strategy        = "SURGE"
    max_surge       = 1
    max_unavailable = 0
  }

  node_config {
    machine_type    = var.machine_type
    disk_type       = "pd-balanced"
    disk_size_gb    = 50
    service_account = google_service_account.nodes.email
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]

    labels = {
      "arena.agilerl.com/pool" = "system"
    }

    workload_metadata_config {
      mode = "GKE_METADATA"
    }

    shielded_instance_config {
      enable_secure_boot          = true
      enable_integrity_monitoring = true
    }
  }
}

# The edge nodes: Traefik takes ports 80 and 443 by hostPort and the operator
# publishes their public addresses as the cluster's DNS. Only these nodes get
# an external IPv4. The taint keeps other pods off, and
# google_compute_firewall.edge_https admits only 443, and 80 for the redirect.
resource "google_container_node_pool" "edge" {
  count          = var.edge_node ? 1 : 0
  name           = "edge"
  cluster        = google_container_cluster.arena.name
  location       = var.region
  node_locations = [data.google_compute_zones.available.names[0]]

  node_count = 1

  management {
    auto_repair  = true
    auto_upgrade = true
  }

  # A new node comes up before the old one drains, so the edge moves with its
  # DNS rows: the operator republishes the new node's address.
  upgrade_settings {
    strategy        = "SURGE"
    max_surge       = 1
    max_unavailable = 0
  }

  network_config {
    enable_private_nodes = false
  }

  node_config {
    machine_type    = var.edge_machine_type
    disk_type       = "pd-balanced"
    disk_size_gb    = 50
    service_account = google_service_account.nodes.email
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
    tags            = [local.edge_tag]

    labels = {
      "arena.agilerl.com/pool" = "edge"
      "arena.agilerl.com/role" = "edge"
    }

    taint {
      key    = "arena.agilerl.com/pool"
      value  = "edge"
      effect = "NO_SCHEDULE"
    }

    workload_metadata_config {
      mode = "GKE_METADATA"
    }

    shielded_instance_config {
      enable_secure_boot          = true
      enable_integrity_monitoring = true
    }
  }
}

# HTTPS (and the redirect to it on 80) to the edge nodes. Each call carries an
# agent key, which the edge checks with Arena before it forwards the call.
resource "google_compute_firewall" "edge_https" {
  count       = var.edge_node ? 1 : 0
  name        = "${local.id}-edge-https"
  network     = google_compute_network.arena.name
  direction   = "INGRESS"
  description = "HTTPS from callers to the cluster's arena-edge nodes"

  source_ranges = var.edge_source_ranges
  target_tags   = [local.edge_tag]

  allow {
    protocol = "tcp"
    ports    = ["80", "443"]
  }
}

# The provisioner's identity. The chart's provisioner ServiceAccount acts as
# it through Workload Identity.
resource "google_service_account" "provisioner" {
  account_id   = "${local.id}-prov"
  display_name = "Arena provisioner (${var.cluster_name})"
  description  = "Creates the job VMs of Arena cluster ${var.cluster_name}"

  depends_on = [google_project_service.apis]
}

resource "google_service_account_iam_member" "provisioner_workload_identity" {
  service_account_id = google_service_account.provisioner.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "serviceAccount:${local.workload_pool}[${local.provisioner_kubernetes_account}]"

  depends_on = [google_container_cluster.arena]
}

# What the provisioner reads anywhere in the project: the catalog, live
# regional quota, zone operations, and VMs, disks and reservations (lists are
# filtered by name in the provisioner).
resource "google_project_iam_custom_role" "provisioner_read" {
  role_id     = "arenaProvisionerRead_${local.suffix}"
  title       = "Arena provisioner reads (${var.cluster_name})"
  description = "Catalog, quota, operation and VM reads for the Arena provisioner"
  permissions = [
    "cloudquotas.quotas.get",
    "compute.acceleratorTypes.get",
    "compute.acceleratorTypes.list",
    "compute.disks.get",
    "compute.disks.list",
    # Lists the catalog's image versions by name.
    "compute.images.list",
    "compute.instances.get",
    "compute.instances.list",
    "compute.machineTypes.get",
    "compute.machineTypes.list",
    # Attaching a NIC needs this on the network as well as
    # compute.subnetworks.use on the subnet, which only the job subnets grant.
    "compute.networks.use",
    # Reads the project-wide quotas, such as GPUS_ALL_REGIONS.
    "compute.projects.get",
    "compute.regions.get",
    "compute.regions.list",
    # Waits for its job routers' inserts and deletes.
    "compute.regionOperations.get",
    "compute.reservations.get",
    "compute.reservations.list",
    # Finds the job routers it made, to delete the idle ones.
    "compute.routers.list",
    "compute.subnetworks.get",
    # Finds a region's GPU data subnets by name.
    "compute.subnetworks.list",
    # Reads back and waits for a job's firewall rule.
    "compute.firewalls.get",
    "compute.globalOperations.get",
    "compute.zoneOperations.get",
    "compute.zones.get",
    "compute.zones.list",
  ]

  depends_on = [google_project_service.apis]
}

# What the provisioner changes, granted only on names starting with its prefix.
resource "google_project_iam_custom_role" "provisioner_owned" {
  role_id     = "arenaProvisionerOwned_${local.suffix}"
  title       = "Arena provisioner writes (${var.cluster_name})"
  description = "VM, disk, reservation and image writes, granted only on the Arena provisioner's names"
  permissions = [
    "compute.disks.create",
    "compute.disks.delete",
    "compute.disks.setLabels",
    # A catalog image is made from the builder VM's disk.
    "compute.disks.useReadOnly",
    # Each job's own rule, which lets only its VMs reach each other.
    "compute.firewalls.create",
    "compute.firewalls.delete",
    "compute.images.create",
    "compute.images.delete",
    "compute.images.get",
    "compute.images.setLabels",
    "compute.images.useReadOnly",
    "compute.instances.create",
    "compute.instances.delete",
    "compute.instances.setLabels",
    "compute.instances.setMetadata",
    "compute.instances.setServiceAccount",
    "compute.instances.setTags",
    "compute.instances.stop",
    "compute.reservations.create",
    "compute.reservations.delete",
  ]

  depends_on = [google_project_service.apis]
}

resource "google_project_iam_member" "provisioner_read" {
  project = var.project_id
  role    = google_project_iam_custom_role.provisioner_read.id
  member  = google_service_account.provisioner.member
}

resource "google_project_iam_member" "provisioner_owned" {
  project = var.project_id
  role    = google_project_iam_custom_role.provisioner_owned.id
  member  = google_service_account.provisioner.member

  condition {
    title       = "${var.name_prefix} resources only"
    description = "VMs, disks, reservations, images and firewall rules whose names start with ${var.name_prefix}-"
    expression  = local.owned_condition
  }
}

# A firewall rule is added to and removed from the job network's policy.
resource "google_project_iam_custom_role" "provisioner_network" {
  role_id     = "arenaProvisionerNetwork_${local.suffix}"
  title       = "Arena provisioner network policy (${var.cluster_name})"
  description = "Adds and removes the Arena provisioner's job firewall rules on the job network"
  permissions = ["compute.networks.updatePolicy"]

  depends_on = [google_project_service.apis]
}

resource "google_project_iam_member" "provisioner_network" {
  project = var.project_id
  role    = google_project_iam_custom_role.provisioner_network.id
  member  = google_service_account.provisioner.member

  condition {
    title       = "Job network only"
    description = "The job network ${google_compute_network.arena.name}"
    expression  = "resource.name.endsWith(\"/global/networks/${google_compute_network.arena.name}\")"
  }
}

# Each job region's Cloud Router and NAT, which the provisioner makes for the
# region's first job and deletes once the region is idle. Granted only on
# routers named <id>-…, never on the home region's, which Terraform keeps.
resource "google_project_iam_custom_role" "provisioner_routers" {
  role_id     = "arenaProvisionerRouters_${local.suffix}"
  title       = "Arena provisioner job routers (${var.cluster_name})"
  description = "Creates and deletes the Cloud Router and NAT of each job region but the home one"
  permissions = [
    "compute.routers.create",
    "compute.routers.delete",
    "compute.routers.get",
    "compute.routers.update",
  ]

  depends_on = [google_project_service.apis]
}

resource "google_project_iam_member" "provisioner_routers" {
  project = var.project_id
  role    = google_project_iam_custom_role.provisioner_routers.id
  member  = google_service_account.provisioner.member

  condition {
    title       = "Job routers only"
    description = "Routers named ${local.id}-<region>, except ${local.home_router}"
    expression  = "resource.name.extract(\"/routers/{name}\").startsWith(\"${local.id}-\") && !resource.name.endsWith(\"/routers/${local.home_router}\")"
  }
}

# The keys come from the locals, not the subnets, so they are known when
# Terraform imports a resource, before any subnet is read.
resource "google_compute_subnetwork_iam_member" "provisioner" {
  for_each = merge(
    { for key in keys(local.job_cidrs) : key => google_compute_subnetwork.jobs[key] },
    { for key in keys(local.gpu_data_subnets) : "gpu-${key}" => google_compute_subnetwork.gpu_data[key] },
    { for key in keys(local.rdma_subnets) : "rdma-${key}" => google_compute_subnetwork.rdma[key] },
  )

  region     = each.value.region
  subnetwork = each.value.name
  role       = "roles/compute.networkUser"
  member     = google_service_account.provisioner.member
}

# Job VMs run as this account. It only writes logs and metrics, so code on a
# job VM gets nothing else in the project from the metadata server.
resource "google_service_account" "job_vm" {
  account_id   = local.network_tag
  display_name = "Arena job VMs (${var.cluster_name})"
  description  = "Runs the job VMs of Arena cluster ${var.cluster_name}; writes logs and metrics only"

  depends_on = [google_project_service.apis]
}

resource "google_project_iam_member" "job_vm" {
  for_each = toset(["roles/logging.logWriter", "roles/monitoring.metricWriter"])

  project = var.project_id
  role    = each.value
  member  = google_service_account.job_vm.member
}

resource "google_service_account_iam_member" "provisioner_acts_as_job_vm" {
  service_account_id = google_service_account.job_vm.name
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.provisioner.member
}

# Experiment data: a private bucket, read and written through the
# S3-compatible endpoint with an HMAC key of its own service account.
resource "google_storage_bucket" "arena_data" {
  name                        = var.storage_bucket_name
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true

  # Parts of an upload cut short are aborted after 7 days, the same on every cloud.
  lifecycle_rule {
    condition {
      age = 7
    }
    action {
      type = "AbortIncompleteMultipartUpload"
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_service_account" "storage" {
  account_id   = "${local.id}-data"
  display_name = "Arena storage (${var.cluster_name})"
  description  = "Reads and writes the experiment bucket of Arena cluster ${var.cluster_name}"

  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket_iam_member" "storage" {
  for_each = toset(["roles/storage.objectAdmin", "roles/storage.legacyBucketReader"])

  bucket = google_storage_bucket.arena_data.name
  role   = each.value
  member = google_service_account.storage.member
}

resource "google_storage_hmac_key" "storage" {
  service_account_email = google_service_account.storage.email
}
