# An Arena cluster in the customer's Azure subscription, the same shape as
# the GCP and AWS modules: a small AKS cluster runs the Arena operator and its
# provisioner, and the provisioner creates a VM per job in the job subnets.
# Job VMs reach the operator's jobs WireGuard interface through an internal
# load balancer in the host VNet, directly in the home region and over VNet
# peering elsewhere. One edge node, the only one with a public address,
# serves the org's deployments; a cluster that only trains has none.
#
# Azure scopes write access by resource group, so the cluster has four:
# <cluster_name> (AKS, networks, identities), <cluster_name>-jobs (empty;
# only the provisioner fills it), <cluster_name>-data (the experiment storage,
# kept on destroy unless --delete-storage) and <cluster_name>-nodes (AKS's
# own). The provisioner and the operator act as user-assigned identities
# through AKS workload identity.

terraform {
  required_version = ">= 1.10.0"

  required_providers {
    azurerm = {
      source = "hashicorp/azurerm"
      # 4.65 is the first to take federated credentials by identity id.
      version = ">= 4.65, < 5.0"
    }
  }
}

provider "azurerm" {
  subscription_id = var.subscription_id
  tenant_id       = var.tenant_id
  # The bootstrap registers the resource providers the cluster needs.
  resource_provider_registrations = "none"

  features {
    resource_group {
      # A jobs group with VMs left in it stops the destroy instead of
      # deleting them.
      prevent_deletion_if_contains_resources = true
    }

    storage {
      # The storage accounts take no shared keys, so Terraform manages them
      # through the management plane only.
      data_plane_available = false
    }
  }
}

locals {
  # Storage account names are global and stop at 24 characters, so names
  # use the cluster name's unique end.
  suffix = substr(var.cluster_name, length(var.cluster_name) - 8, 8)
  id     = "arena-${local.suffix}"
  tags = {
    "managed-by"    = "arena"
    "arena-cluster" = var.cluster_name
  }
}

resource "azurerm_resource_group" "arena" {
  name     = var.cluster_name
  location = var.region
  tags     = local.tags
}

# Where the provisioner makes job VMs, their disks and NICs, and the NAT
# gateways of the job regions other than the home one.
resource "azurerm_resource_group" "jobs" {
  name     = "${var.cluster_name}-jobs"
  location = var.region
  tags     = local.tags
}

resource "azurerm_resource_group" "data" {
  name     = "${var.cluster_name}-data"
  location = var.region
  tags     = local.tags
}

# Keep the first choice across retries, even if Azure offers more zones.
resource "terraform_data" "system_zone" {
  input = var.system_zone_candidates == null ? (var.system_single_zone ? "1" : "") : try(var.system_zone_candidates[0], "")

  lifecycle {
    ignore_changes = [input]
  }
}

# The agent host: AKS with Entra sign-in and Azure RBAC only, no local
# accounts, so every call to the API server is checked against Entra.
resource "azurerm_kubernetes_cluster" "arena" {
  name                = var.cluster_name
  location            = var.region
  resource_group_name = azurerm_resource_group.arena.name
  dns_prefix          = var.cluster_name
  node_resource_group = "${var.cluster_name}-nodes"
  kubernetes_version  = var.kubernetes_version
  sku_tier            = "Standard"
  tags                = local.tags

  lifecycle {
    precondition {
      condition = var.system_zone_candidates == null ? true : (
        terraform_data.system_zone.input == "" ? length(var.system_zone_candidates) == 0 :
        contains(var.system_zone_candidates, terraform_data.system_zone.input)
      )
      error_message = "The saved AKS system zone conflicts with the live pool or available zones. Refusing to move the system nodes."
    }
  }

  automatic_upgrade_channel = "patch"
  node_os_upgrade_channel   = "NodeImage"

  oidc_issuer_enabled       = true
  workload_identity_enabled = true
  local_account_disabled    = true
  # AWS and GCP have no second way to run commands on the cluster.
  run_command_enabled = false

  azure_active_directory_role_based_access_control {
    tenant_id          = var.tenant_id
    azure_rbac_enabled = true
  }

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.aks.id]
  }

  # The operator, the provisioner and the jobs WireGuard interface.
  default_node_pool {
    name                        = "system"
    temporary_name_for_rotation = "systemtmp"
    vm_size                     = var.machine_type
    vnet_subnet_id              = azurerm_subnet.host.id
    orchestrator_version        = var.kubernetes_version
    auto_scaling_enabled        = true
    min_count                   = var.host_min_node_count
    max_count                   = var.host_max_node_count
    os_disk_size_gb             = 50
    zones                       = terraform_data.system_zone.input == "" ? null : [terraform_data.system_zone.input]

    node_labels = {
      "arena.agilerl.com/pool" = "system"
    }

    upgrade_settings {
      max_surge = "1"
    }
  }

  # Pods and services take ranges inside network_cidr, so no cluster's
  # ranges overlap another's or the job networks.
  network_profile {
    network_plugin      = "azure"
    network_plugin_mode = "overlay"
    network_data_plane  = "cilium"
    network_policy      = "cilium"
    pod_cidr            = local.pod_cidr
    service_cidr        = local.service_cidr
    dns_service_ip      = cidrhost(local.service_cidr, 10)
    load_balancer_sku   = "standard"
    outbound_type       = "userAssignedNATGateway"
  }

  # The host subnet has no default outbound access, so the nodes need its NAT
  # gateway from their first boot.
  depends_on = [
    azurerm_role_assignment.aks_network,
    azurerm_subnet_nat_gateway_association.host,
    azurerm_subnet_network_security_group_association.host,
  ]
}

# The edge node: Traefik takes ports 80 and 443 by hostPort and the operator
# publishes its public address as the cluster's DNS. Only this pool gets
# public IPv4s. The taint keeps other pods off; AKS opens 80 and 443 on its
# own NSG, and azurerm_network_security_rule.edge_https admits them only from
# edge_source_ranges.
resource "azurerm_kubernetes_cluster_node_pool" "edge" {
  count                       = var.edge_node ? 1 : 0
  name                        = "edge"
  temporary_name_for_rotation = "edgetmp"
  kubernetes_cluster_id       = azurerm_kubernetes_cluster.arena.id
  vm_size                     = var.edge_machine_type
  vnet_subnet_id              = azurerm_subnet.edge[0].id
  orchestrator_version        = var.kubernetes_version
  mode                        = "User"
  node_count                  = 1
  os_disk_size_gb             = 50

  node_public_ip_enabled = true

  node_labels = {
    "arena.agilerl.com/pool" = "edge"
    "arena.agilerl.com/role" = "edge"
  }

  node_taints = ["arena.agilerl.com/pool=edge:NoSchedule"]

  node_network_profile {
    allowed_host_ports {
      port_start = 80
      port_end   = 80
      protocol   = "TCP"
    }

    allowed_host_ports {
      port_start = 443
      port_end   = 443
      protocol   = "TCP"
    }
  }

  # A new node comes up before the old one drains, so the edge moves with its
  # DNS rows: the operator republishes the new node's address.
  upgrade_settings {
    max_surge = "1"
  }

  depends_on = [
    azurerm_subnet_network_security_group_association.edge,
    azurerm_subnet_nat_gateway_association.edge,
  ]
}

# Experiment data: a private container. It takes no shared keys; the operator
# reads and writes it as its own identity and hands workloads user-delegation
# SAS. Blob deletes the uncommitted blocks of an upload cut short after 7
# days, as the other clouds' lifecycle rules do.
resource "azurerm_storage_account" "arena_data" {
  name                            = var.storage_account_name
  resource_group_name             = azurerm_resource_group.data.name
  location                        = var.region
  account_kind                    = "StorageV2"
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  is_hns_enabled                  = true
  min_tls_version                 = "TLS1_2"
  shared_access_key_enabled       = false
  allow_nested_items_to_be_public = false
  tags                            = local.tags
}

resource "azurerm_storage_container" "arena_data" {
  name                  = var.storage_bucket_name
  storage_account_id    = azurerm_storage_account.arena_data.id
  container_access_type = "private"
}

# The shared filesystem: an Azure Files NFS share that only the cluster's
# nodes reach, through their subnets' storage service endpoints, as AWS's
# mount targets admit only the EKS cluster's security group. NFS shares need a premium
# FileStorage account and take no HTTPS.
resource "azurerm_storage_account" "files" {
  count                           = var.provision_shared_filesystem ? 1 : 0
  name                            = "arena${local.suffix}files"
  resource_group_name             = azurerm_resource_group.arena.name
  location                        = var.region
  account_kind                    = "FileStorage"
  account_tier                    = "Premium"
  account_replication_type        = "LRS"
  https_traffic_only_enabled      = false
  shared_access_key_enabled       = false
  allow_nested_items_to_be_public = false
  tags                            = local.tags

  network_rules {
    default_action             = "Deny"
    virtual_network_subnet_ids = concat([azurerm_subnet.host.id], azurerm_subnet.edge[*].id)
  }
}

resource "azurerm_storage_share" "shared" {
  count              = var.provision_shared_filesystem ? 1 : 0
  name               = "arena-shared"
  storage_account_id = azurerm_storage_account.files[0].id
  quota              = var.filesystem_size_gib
  enabled_protocol   = "NFS"
}
