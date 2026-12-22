output "cluster_name" {
  value = azurerm_kubernetes_cluster.arena.name
}

output "cluster_id" {
  value = azurerm_kubernetes_cluster.arena.id
}

output "context" {
  description = "The context az aks get-credentials writes."
  value       = azurerm_kubernetes_cluster.arena.name
}

output "region" {
  value = var.region
}

output "subscription_id" {
  value = var.subscription_id
}

output "resource_group" {
  value = azurerm_resource_group.arena.name
}

output "storage_account" {
  value = azurerm_storage_account.arena_data.name
}

output "storage_bucket" {
  value = azurerm_storage_container.arena_data.name
}

output "storage_class_name" {
  value = var.provision_shared_filesystem ? "arena-shared" : null
}

output "filesystem_id" {
  description = "The shared NFS share's ARM id, null without the shared filesystem."
  value       = one(azurerm_storage_share.shared[*].id)
}

output "job_network" {
  description = "The job network, as Arena's install route takes it (azure): the identities the chart's ServiceAccounts act as, the jobs group, the home region's job subnet and NSG, and each other job region's."
  value = {
    provisionerClientId    = azurerm_user_assigned_identity.provisioner.client_id
    operatorClientId       = azurerm_user_assigned_identity.operator.client_id
    jobIdentityId          = azurerm_user_assigned_identity.job.id
    resourceGroup          = azurerm_resource_group.jobs.name
    subnetId               = azurerm_subnet.jobs[var.region].id
    networkSecurityGroupId = azurerm_network_security_group.jobs[var.region].id
    vnetCidr               = local.host_vnet_cidr
    # The provisioner opens a job region's NAT gateway in this group for its
    # first job and deletes it once the region is idle. The home region's is
    # Terraform's.
    regions = {
      for region in local.other_regions : region => {
        subnetId               = azurerm_subnet.jobs[region].id
        networkSecurityGroupId = azurerm_network_security_group.jobs[region].id
        vnetCidr               = local.job_vnet_cidrs[region]
        egress = {
          resourceGroup = azurerm_resource_group.jobs.name
        }
      }
    }
  }
}
