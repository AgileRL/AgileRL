variable "cluster_name" {
  type        = string
  description = "The cluster's name in the cloud, as Arena registered it: a slug ending in -<8 letters or digits>. The AKS cluster and the main resource group take it; the jobs, data and nodes groups add -jobs, -data and -nodes, and every other resource is named arena-<those 8 characters>."

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,30}-[a-z0-9]{8}$", var.cluster_name))
    error_message = "cluster_name must be a lowercase slug of at most 40 characters ending in -<8 letters or digits>."
  }
}

variable "name_prefix" {
  type        = string
  description = "The prefix the provisioner names and tags every resource it makes by: the agent values' provisioner.namePrefix, which Arena names for the cluster."

  validation {
    condition     = can(regex("^byoc-[a-z][a-z0-9]{2,4}$", var.name_prefix))
    error_message = "name_prefix must match ^byoc-[a-z][a-z0-9]{2,4}$."
  }
}

variable "subscription_id" {
  type        = string
  description = "The Azure subscription the cluster, its job network and its storage go in."

  validation {
    condition     = can(regex("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", var.subscription_id))
    error_message = "subscription_id must be a lowercase UUID."
  }
}

variable "tenant_id" {
  type        = string
  description = "The Entra tenant of the subscription, which signs in to the cluster."

  validation {
    condition     = can(regex("^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", var.tenant_id))
    error_message = "tenant_id must be a lowercase UUID."
  }
}

variable "region" {
  type        = string
  description = "Region of the agent host, the data storage account and the home job subnet."

  validation {
    condition     = length(var.region) > 0
    error_message = "region must not be empty."
  }
}

variable "regions" {
  type        = list(string)
  description = "Regions job VMs may run in, including region. Each other region gets a job VNet, from the /18s of network_cidr in list order, peered with the host VNet. The home region has a NAT gateway from Terraform; the provisioner makes each other region's when its first job lands there. Only append: a region's ranges come from its place in the list."

  validation {
    condition     = length(var.regions) > 0 && length(var.regions) <= 53 && length(distinct(var.regions)) == length(var.regions) && contains(var.regions, var.region)
    error_message = "regions needs 1 to 53 distinct regions, one of them region."
  }
}

variable "network_cidr" {
  type        = string
  description = "The /12 the cluster's networks take: its last /16 is the host VNet, the one before it the AKS pods, the first /20 of the one before that the AKS services, and the nth job region other than region gets its nth /18, with jobs in the upper /19. Arena picks one that no other Arena cluster in the subscription and none of Arena's own networks use."

  validation {
    condition     = try(cidrsubnet(var.network_cidr, 0, 0) == var.network_cidr && endswith(var.network_cidr, "/12"), false)
    error_message = "network_cidr must be an IPv4 /12 that starts on its boundary, such as 10.128.0.0/12."
  }
}

variable "kubernetes_version" {
  type        = string
  description = "The AKS minor release, such as 1.35. AKS keeps the patch release current."
  default     = "1.35"

  validation {
    condition     = try(tonumber(regex("^1\\.([0-9]+)$", var.kubernetes_version)[0]) >= 30, false)
    error_message = "kubernetes_version must be a minor release such as 1.35, and 1.30 or later."
  }
}

variable "machine_type" {
  type        = string
  description = "VM size of the agent host's nodes. The operator and the provisioner each request under 1 CPU and 1 GiB and burst to 3 CPUs and 4 GiB."

  validation {
    condition     = length(var.machine_type) > 0
    error_message = "machine_type must not be empty."
  }
}

variable "host_min_node_count" {
  type        = number
  description = "Fewest nodes in the agent host's pool."
}

variable "host_max_node_count" {
  type        = number
  description = "Most nodes in the agent host's pool."

  validation {
    condition     = var.host_max_node_count >= var.host_min_node_count
    error_message = "host_max_node_count must be at least host_min_node_count."
  }
}

variable "storage_account_name" {
  type        = string
  description = "The experiment-data storage account Arena registered for the cluster: arena<8 letters or digits>data. Storage account names are global across Azure."

  validation {
    condition     = can(regex("^arena[a-z0-9]{8}data$", var.storage_account_name))
    error_message = "storage_account_name must match ^arena[a-z0-9]{8}data$."
  }
}

variable "storage_bucket_name" {
  type        = string
  description = "The experiment-data container Arena registered for the cluster."
}

variable "provision_shared_filesystem" {
  type        = bool
  description = "Whether the cluster gets an Azure Files NFS share that the host's pods mount as the arena-shared storage class."
  default     = false
}

variable "filesystem_size_gib" {
  type        = number
  description = "Size of the shared NFS share. Premium Azure Files shares start at 100 GiB."
  default     = 256

  validation {
    condition     = var.filesystem_size_gib >= 100 && floor(var.filesystem_size_gib) == var.filesystem_size_gib
    error_message = "filesystem_size_gib must be a whole number of at least 100."
  }
}

variable "edge_node" {
  type        = bool
  description = "Whether the cluster gets the edge node, its public IPv4 and the rule that admits 443 and 80 to it. A cluster that only trains serves no deployments and needs none of them."
  default     = true
}

variable "edge_machine_type" {
  type        = string
  description = "VM size of the edge pool's one node, which runs only the arena-edge Traefik and the node's system pods."
  default     = "Standard_D2as_v7"
}

variable "edge_source_ranges" {
  type        = list(string)
  description = "IPv4 ranges that may call the cluster's deployments. The edge node admits TCP 443, and 80 for the https redirect, from these only, and every call also needs one of the agent's keys. The default admits anyone."
  default     = ["0.0.0.0/0"]

  validation {
    condition     = length(var.edge_source_ranges) > 0 && alltrue([for range in var.edge_source_ranges : try(cidrnetmask(range) != "" && cidrsubnet(range, 0, 0) == range, false)])
    error_message = "edge_source_ranges must list at least one IPv4 network with a prefix length and no host bits, such as 203.0.113.0/24."
  }
}

variable "system_single_zone" {
  type        = bool
  description = "Pin the system node pool to availability zone 1 so single-zone LRS Managed Disks (such as the trace database's) always reattach after a node replacement. False leaves zones unset so existing clusters are not rotated."
  default     = false
}

variable "system_zone_candidates" {
  type        = list(string)
  description = "Ordered zones for the AKS system pool. An empty list selects regional placement. Null uses system_single_zone."
  default     = null
}
