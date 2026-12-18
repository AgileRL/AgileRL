variable "cluster_name" {
  type        = string
  description = "The cluster's name in the cloud, as Arena registered it: a slug ending in -<8 letters or digits>. The GKE cluster takes it; every other resource is named arena-<those 8 characters>."

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,30}-[a-z0-9]{8}$", var.cluster_name))
    error_message = "cluster_name must be a lowercase slug of at most 40 characters ending in -<8 letters or digits>."
  }
}

variable "name_prefix" {
  type        = string
  description = "The prefix the provisioner names and labels every resource it makes by: the agent values' provisioner.namePrefix, which Arena names for the cluster. The provisioner may change only resources whose names start with it and a hyphen."

  validation {
    condition     = can(regex("^byoc-[a-z][a-z0-9]{2,4}$", var.name_prefix))
    error_message = "name_prefix must match ^byoc-[a-z][a-z0-9]{2,4}$."
  }
}

variable "project_id" {
  type        = string
  description = "The GCP project the agent host, the job network and the bucket go in."
}

variable "region" {
  type        = string
  description = "Region of the agent host and the data bucket."
}

variable "regions" {
  type        = list(string)
  description = "Regions job VMs may run in. Each gets a /22 job subnet from the first /16 of network_cidr. The home region (region) has a Cloud NAT from Terraform; the provisioner makes each other region's when its first job lands there. The provisioner's gcp.regions must be these."

  validation {
    condition     = length(var.regions) > 0 && length(var.regions) <= 64 && length(distinct(var.regions)) == length(var.regions)
    error_message = "regions needs 1 to 64 distinct regions."
  }
}

variable "network_cidr" {
  type        = string
  description = "The /15 the cluster's network takes: its first /16 holds a /22 job subnet per job region, its second the agent host's nodes (/24), pods (/18) and services (/20). Arena picks one that no other Arena cluster in the project and none of Arena's own networks use. The default is the range every cluster had before Arena picked one, which Arena's own GCP agent host also uses."
  default     = "10.20.0.0/15"

  validation {
    condition     = try(cidrsubnet(var.network_cidr, 0, 0) == var.network_cidr && endswith(var.network_cidr, "/15"), false)
    error_message = "network_cidr must be an IPv4 /15 that starts on its boundary, such as 10.64.0.0/15."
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

variable "machine_type" {
  type        = string
  description = "Machine type of the agent host's node. The operator and the provisioner each request under 1 CPU and 1 GiB and burst to 3 CPUs and 4 GiB."
}

variable "storage_bucket_name" {
  type        = string
  description = "The experiment-data bucket Arena registered for the cluster."
}

variable "gpu_data_networks" {
  type        = number
  description = "GPU data networks, each a VPC with a subnet in every job region. Multi-node jobs on A3 High attach the first 4, on A3 Mega all 8. 0 makes none, and such jobs then use the job network alone."
  default     = 8

  validation {
    condition     = var.gpu_data_networks >= 0 && var.gpu_data_networks <= 8 && floor(var.gpu_data_networks) == var.gpu_data_networks
    error_message = "gpu_data_networks must be a whole number from 0 to 8."
  }
}

variable "rdma_zones" {
  type        = list(string)
  description = "Zones where A3 Ultra and A4 jobs get GPUDirect RDMA: each gets a RoCE network with 8 subnets. Each zone must be in a job region, and needs gpu_data_networks of at least 1. These machines need reserved, flex-start or spot capacity, so list the zones of your reservations. Only append: a zone's subnet ranges come from its place in the list."
  default     = []

  validation {
    condition = alltrue([
      for zone in var.rdma_zones : contains(var.regions, regex("^(.*)-[a-z]$", zone)[0])
    ])
    error_message = "Each of rdma_zones must be a zone of one of the job regions."
  }

  validation {
    condition     = length(distinct(var.rdma_zones)) == length(var.rdma_zones) && length(var.rdma_zones) <= 32
    error_message = "rdma_zones must be up to 32 distinct zones."
  }

  validation {
    condition     = length(var.rdma_zones) == 0 || var.gpu_data_networks >= 1
    error_message = "rdma_zones needs gpu_data_networks of at least 1, for the RDMA VMs' second gVNIC."
  }
}

variable "edge_node" {
  type        = bool
  description = "Whether the cluster gets the edge node, its public IPv4 and the rule that admits 443 and 80 to it. A cluster that only trains serves no deployments and needs none of them."
  default     = true
}

variable "edge_machine_type" {
  type        = string
  description = "Machine type of the edge pool's one node, which runs only the arena-edge Traefik and the node's system pods."
  default     = "e2-medium"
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
