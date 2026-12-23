# Identities. The chart's ServiceAccounts act as user-assigned identities
# through AKS workload identity: the provisioner as azurerm_user_assigned_identity.provisioner
# and the operator as azurerm_user_assigned_identity.operator.
#
# The provisioner writes only in the jobs group. It attaches NICs only to the
# job subnets, edits rules only on the job NSGs, attaches NAT gateways only to
# the job subnets outside the home region, gives VMs only the job
# identity, and reads only VM sizes, regions, quota and its operations'
# status elsewhere in the subscription.
# Job VMs run as the job identity, which has no roles, so code on a job VM
# gets nothing in the subscription from the metadata service.

data "azurerm_client_config" "current" {}

# AKS's own identity, which puts the host's nodes and internal load
# balancers in the host VNet.
resource "azurerm_user_assigned_identity" "aks" {
  name                = "${local.id}-aks"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  tags                = local.tags
}

resource "azurerm_role_assignment" "aks_network" {
  scope                = azurerm_virtual_network.host.id
  role_definition_name = "Network Contributor"
  principal_id         = azurerm_user_assigned_identity.aks.principal_id
  principal_type       = "ServicePrincipal"
}

# Whoever creates the cluster administers it through Entra, as the EKS access
# entry does for the AWS caller. A later apply by someone else keeps it.
resource "azurerm_role_assignment" "caller_cluster_admin" {
  scope                = azurerm_kubernetes_cluster.arena.id
  role_definition_name = "Azure Kubernetes Service RBAC Cluster Admin"
  principal_id         = data.azurerm_client_config.current.object_id

  lifecycle {
    ignore_changes = [principal_id]
  }
}

resource "azurerm_user_assigned_identity" "provisioner" {
  name                = "${local.id}-provisioner"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  tags                = local.tags
}

resource "azurerm_federated_identity_credential" "provisioner" {
  name                      = "arena-byoc-agent-provisioner"
  user_assigned_identity_id = azurerm_user_assigned_identity.provisioner.id
  issuer                    = azurerm_kubernetes_cluster.arena.oidc_issuer_url
  subject                   = "system:serviceaccount:arena:arena-byoc-agent-provisioner"
  audience                  = ["api://AzureADTokenExchange"]
}

resource "azurerm_user_assigned_identity" "job" {
  name                = "${local.id}-job"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  tags                = local.tags
}

# The job resources the provisioner creates and cleans up in the jobs group.
resource "azurerm_role_definition" "provisioner_jobs" {
  name        = "Arena provisioner jobs (${var.cluster_name})"
  scope       = azurerm_resource_group.jobs.id
  description = "Job VM, disk, NIC, security group and NAT gateway permissions in the jobs group of ${var.cluster_name}"

  permissions {
    actions = [
      "Microsoft.Compute/availabilitySets/*",
      "Microsoft.Compute/capacityReservationGroups/*",
      "Microsoft.Compute/disks/*",
      "Microsoft.Compute/virtualMachines/*",
      "Microsoft.Network/applicationSecurityGroups/*",
      "Microsoft.Network/natGateways/*",
      "Microsoft.Network/networkInterfaces/*",
      "Microsoft.Network/publicIPAddresses/*",
    ]
  }

  assignable_scopes = [azurerm_resource_group.jobs.id]
}

resource "azurerm_role_assignment" "provisioner_jobs" {
  scope              = azurerm_resource_group.jobs.id
  role_definition_id = azurerm_role_definition.provisioner_jobs.role_definition_resource_id
  principal_id       = azurerm_user_assigned_identity.provisioner.principal_id
  principal_type     = "ServicePrincipal"
}

# What the provisioner reads in the rest of the subscription, as GCP's read
# role: VM sizes, regions, quota usage, and the status of its own compute and
# network operations. Not Reader, which would also show it deployment history
# and let it boot the customer's private images.
resource "azurerm_role_definition" "provisioner_read" {
  name        = "Arena provisioner reads (${var.cluster_name})"
  scope       = "/subscriptions/${var.subscription_id}"
  description = "VM size, region, quota and operation reads for the Arena provisioner of ${var.cluster_name}"

  permissions {
    actions = [
      "Microsoft.Compute/locations/diskOperations/read",
      "Microsoft.Compute/locations/operations/read",
      "Microsoft.Compute/locations/usages/read",
      "Microsoft.Compute/skus/read",
      "Microsoft.Network/locations/operationResults/read",
      "Microsoft.Network/locations/operations/read",
      "Microsoft.Resources/subscriptions/locations/read",
    ]
  }

  assignable_scopes = ["/subscriptions/${var.subscription_id}"]
}

resource "azurerm_role_assignment" "provisioner_read" {
  scope              = "/subscriptions/${var.subscription_id}"
  role_definition_id = azurerm_role_definition.provisioner_read.role_definition_resource_id
  principal_id       = azurerm_user_assigned_identity.provisioner.principal_id
  principal_type     = "ServicePrincipal"
}

resource "azurerm_role_assignment" "provisioner_job_identity" {
  scope                = azurerm_user_assigned_identity.job.id
  role_definition_name = "Managed Identity Operator"
  principal_id         = azurerm_user_assigned_identity.provisioner.principal_id
  principal_type       = "ServicePrincipal"
}

# Attaches a job VM's NIC to a job subnet.
resource "azurerm_role_definition" "job_subnet" {
  name        = "Arena job subnet user (${var.cluster_name})"
  scope       = azurerm_resource_group.arena.id
  description = "Attaches the Arena provisioner's job VMs to the job subnets of ${var.cluster_name}"

  permissions {
    actions = [
      "Microsoft.Network/virtualNetworks/subnets/read",
      "Microsoft.Network/virtualNetworks/subnets/join/action",
    ]
  }

  assignable_scopes = [azurerm_resource_group.arena.id]
}

resource "azurerm_role_assignment" "provisioner_job_subnet" {
  for_each = azurerm_subnet.jobs

  scope              = each.value.id
  role_definition_id = azurerm_role_definition.job_subnet.role_definition_resource_id
  principal_id       = azurerm_user_assigned_identity.provisioner.principal_id
  principal_type     = "ServicePrincipal"
}

# Each job's own NSG rules, which let only its VMs reach each other.
resource "azurerm_role_definition" "job_nsg" {
  name        = "Arena job NSG rules (${var.cluster_name})"
  scope       = azurerm_resource_group.arena.id
  description = "Adds and removes the Arena provisioner's job rules on the job NSGs of ${var.cluster_name}"

  permissions {
    actions = [
      "Microsoft.Network/networkSecurityGroups/read",
      "Microsoft.Network/networkSecurityGroups/securityRules/read",
      "Microsoft.Network/networkSecurityGroups/securityRules/write",
      "Microsoft.Network/networkSecurityGroups/securityRules/delete",
    ]
  }

  assignable_scopes = [azurerm_resource_group.arena.id]
}

resource "azurerm_role_assignment" "provisioner_job_nsg" {
  for_each = azurerm_network_security_group.jobs

  scope              = each.value.id
  role_definition_id = azurerm_role_definition.job_nsg.role_definition_resource_id
  principal_id       = azurerm_user_assigned_identity.provisioner.principal_id
  principal_type     = "ServicePrincipal"
}

# Each job region but the home one gets its NAT gateway from the provisioner
# when its first job lands. Attaching one is a write to the subnet, and Azure
# checks join on the subnet's NSG for every subnet write.
resource "azurerm_role_definition" "job_subnet_egress" {
  name        = "Arena job subnet egress (${var.cluster_name})"
  scope       = azurerm_resource_group.arena.id
  description = "Attaches NAT gateways to the job subnets of ${var.cluster_name} outside its home region"

  permissions {
    actions = [
      "Microsoft.Network/virtualNetworks/subnets/write",
    ]
  }

  assignable_scopes = [azurerm_resource_group.arena.id]
}

resource "azurerm_role_assignment" "provisioner_job_subnet_egress" {
  for_each = { for region, subnet in azurerm_subnet.jobs : region => subnet if region != var.region }

  scope              = each.value.id
  role_definition_id = azurerm_role_definition.job_subnet_egress.role_definition_resource_id
  principal_id       = azurerm_user_assigned_identity.provisioner.principal_id
  principal_type     = "ServicePrincipal"
}

resource "azurerm_role_definition" "job_nsg_egress" {
  name        = "Arena job NSG join (${var.cluster_name})"
  scope       = azurerm_resource_group.arena.id
  description = "Joins the job NSGs of ${var.cluster_name} outside its home region, which a job subnet write needs"

  permissions {
    actions = [
      "Microsoft.Network/networkSecurityGroups/join/action",
    ]
  }

  assignable_scopes = [azurerm_resource_group.arena.id]
}

resource "azurerm_role_assignment" "provisioner_job_nsg_egress" {
  for_each = { for region, nsg in azurerm_network_security_group.jobs : region => nsg if region != var.region }

  scope              = each.value.id
  role_definition_id = azurerm_role_definition.job_nsg_egress.role_definition_resource_id
  principal_id       = azurerm_user_assigned_identity.provisioner.principal_id
  principal_type     = "ServicePrincipal"
}

# The operator's identity sits in the data group and is kept with the
# storage; its federated credential is tied to this cluster's issuer and goes
# with the cluster.
resource "azurerm_user_assigned_identity" "operator" {
  name                = "${local.id}-operator"
  resource_group_name = azurerm_resource_group.data.name
  location            = var.region
  tags                = local.tags
}

resource "azurerm_federated_identity_credential" "operator" {
  name                      = "arena-byoc-agent"
  user_assigned_identity_id = azurerm_user_assigned_identity.operator.id
  issuer                    = azurerm_kubernetes_cluster.arena.oidc_issuer_url
  subject                   = "system:serviceaccount:arena:arena-byoc-agent"
  audience                  = ["api://AzureADTokenExchange"]
}

resource "azurerm_role_assignment" "operator_data" {
  scope                = azurerm_storage_container.arena_data.id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = azurerm_user_assigned_identity.operator.principal_id
  principal_type       = "ServicePrincipal"
}

# Signs the user-delegation SAS the operator gives workloads.
resource "azurerm_role_assignment" "operator_delegator" {
  scope                = azurerm_storage_account.arena_data.id
  role_definition_name = "Storage Blob Delegator"
  principal_id         = azurerm_user_assigned_identity.operator.principal_id
  principal_type       = "ServicePrincipal"
}
