variable "cluster_name" {
  type = string
}

variable "tenant_id" {
  type = string
}

variable "region" {
  type    = string
  default = ""
}

variable "storage_region" {
  type    = string
  default = ""
}

variable "project_id" {
  type    = string
  default = ""
}

variable "storage_project_id" {
  type    = string
  default = ""
}

variable "subnet_id" {
  type    = string
  default = ""
}

variable "service_account_id" {
  type    = string
  default = ""
}

variable "storage_bucket_name" {
  type = string
}

variable "storage_endpoint" {
  type = string
}

variable "kubernetes_version" {
  type    = string
  default = "1.35"
}

variable "etcd_cluster_size" {
  type    = number
  default = 3
}

variable "arena_min_node_count" {
  type    = number
  default = 2
}

variable "arena_max_node_count" {
  type    = number
  default = 10
}

variable "arena_platform" {
  type    = string
  default = "cpu-e2"
}

variable "arena_preset" {
  type    = string
  default = "2vcpu-8gb"
}

variable "workers" {
  type = list(object({
    name               = string
    min_node_count     = number
    max_node_count     = number
    platform           = string
    preset             = string
    gpu_drivers_preset = string
  }))
}

variable "object_storage_size_gib" {
  type = number
}

variable "provision_shared_filesystem" {
  type    = bool
  default = true
}

variable "filesystem_type" {
  type    = string
  default = "NETWORK_SSD"
}

variable "filesystem_size_gib" {
  type    = number
  default = 256
}

variable "filesystem_mount_tag" {
  type    = string
  default = "csi-storage"
}

variable "edge_node" {
  type        = bool
  description = "Whether the cluster gets the edge node, its public IPv4 and the rule that admits 443 and 80 to it. A cluster that only trains serves no deployments and needs none of them."
  default     = true
}

variable "edge_platform" {
  type        = string
  description = "Compute platform of the edge group's one node, which runs only the arena-edge Traefik and the node's system pods."
  default     = "cpu-d3"
}

variable "edge_preset" {
  type        = string
  description = "Preset of the edge group's one node."
  default     = "2vcpu-8gb"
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
