variable "cluster_name" {
  type = string
}

variable "region" {
  type = string
}

variable "network_cidr" {
  type        = string
  description = "The /12 the cluster's VPCs take: job region n (job_regions.tf) gets its nth /16 and the cluster's own VPC its last. Arena picks one that no other Arena cluster in the account and none of Arena's own networks use. Null keeps the ranges every cluster had before Arena picked one: the VPC 10.0.0.0/16 and job regions from 10.64.0.0/10."
  default     = null

  validation {
    condition     = var.network_cidr == null || try(cidrsubnet(var.network_cidr, 0, 0) == var.network_cidr && endswith(var.network_cidr, "/12"), false)
    error_message = "network_cidr must be an IPv4 /12 that starts on its boundary, such as 10.128.0.0/12."
  }
}

variable "storage_bucket_name" {
  type = string
}

variable "storage_endpoint" {
  type = string
}

variable "kubernetes_version" {
  type    = string
  default = "1.36"
}

variable "arena_min_node_count" {
  type    = number
  default = 2
}

variable "arena_max_node_count" {
  type    = number
  default = 10
}

variable "arena_instance_type" {
  type    = string
  default = "t3.small"
}

variable "arena_single_zone" {
  description = "Keep the arena host node group in one availability zone so single-zone EBS volumes (such as the trace database's) always reattach after a node replacement. False keeps both subnets so existing clusters are not replaced."
  type        = bool
  default     = false
}

variable "provision_shared_filesystem" {
  type    = bool
  default = false
}

variable "enable_gateway_api" {
  type    = bool
  default = false
}

variable "workers" {
  type = list(object({
    name           = string
    min_node_count = number
    max_node_count = number
    instance_type  = string
    num_gpus       = number
  }))
  default = []
}

variable "job_vms" {
  description = "Run jobs on VMs the operator's provisioner makes per job, in private subnets of this VPC (jobs.tf)."
  type        = bool
  default     = false
}

variable "name_prefix" {
  description = "With job_vms, the provisioner's arena:provisioner tag and the start of every name it makes: the agent values' provisioner.namePrefix, which Arena names for the cluster. Null without job_vms."
  type        = string
  default     = null

  validation {
    condition     = var.job_vms ? can(regex("^byoc-[a-z][a-z0-9]{2,4}$", var.name_prefix)) : var.name_prefix == null
    error_message = "name_prefix must match ^byoc-[a-z][a-z0-9]{2,4}$ with job_vms, and be null without it."
  }
}

variable "regions" {
  description = "With job_vms, every region job VMs may run in. Jobs in var.region use this VPC; each other region gets a job VPC peered with it (job_regions.tf). Empty: var.region alone. Each must be in job_regions.tf's job_region_numbers."
  type        = list(string)
  default     = []

  validation {
    condition     = length(distinct(var.regions)) == length(var.regions)
    error_message = "regions must not repeat a region."
  }

  validation {
    condition = alltrue([
      for region in var.regions : region == var.region || contains(keys(local.job_region_numbers), region)
    ])
    error_message = "Each of regions must be the cluster's region or one job_region_numbers numbers."
  }
}

variable "edge_node" {
  description = "Whether the cluster gets the edge node, its public IPv4 and the rule that admits 443 and 80 to it. A cluster that only trains serves no deployments and needs none of them."
  type        = bool
  default     = true
}

variable "edge_instance_type" {
  description = "Instance type of the edge group's one node, which runs only the arena-edge Traefik and the node's system pods."
  type        = string
  default     = "t3.small"
}

variable "edge_source_ranges" {
  description = "IPv4 ranges that may call the cluster's deployments. The edge node admits TCP 443, and 80 for the https redirect, from these only, and every call also needs one of the agent's keys. The default admits anyone."
  type        = list(string)
  default     = ["0.0.0.0/0"]

  validation {
    condition     = length(var.edge_source_ranges) > 0 && alltrue([for range in var.edge_source_ranges : try(cidrnetmask(range) != "" && cidrsubnet(range, 0, 0) == range, false)])
    error_message = "edge_source_ranges must list at least one IPv4 network with a prefix length and no host bits, such as 203.0.113.0/24."
  }
}
