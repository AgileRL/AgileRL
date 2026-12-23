# Network: network_cidr is 16 /16s. The last is the host VNet: the host
# subnet in its first /20, the edge subnet in the /24 after it, and the home
# job subnet in its upper /17. The one before is the AKS pod range and the
# first /20 of the one before that the service range. The other 13 hold 52
# /18s: the nth job region other than the home one, in regions order, gets
# the nth /18 as a VNet of its own, peered both ways with the host VNet, and
# its upper /19 as the job subnet. Arena only appends regions, so no range
# ever moves.
#
# No subnet has Azure's default outbound access: egress leaves only through
# a NAT gateway. Job subnets are closed, as on AWS and GCP, and job VMs reach
# the host and edge subnets only on the jobs WireGuard.
locals {
  host_vnet_cidr = cidrsubnet(var.network_cidr, 4, 15)
  pod_cidr       = cidrsubnet(var.network_cidr, 4, 14)
  service_cidr   = cidrsubnet(var.network_cidr, 8, 208)
  host_cidr      = cidrsubnet(local.host_vnet_cidr, 4, 0)
  edge_cidr      = cidrsubnet(local.host_vnet_cidr, 8, 16)
  other_regions  = [for region in var.regions : region if region != var.region]
  job_vnet_cidrs = merge(
    { (var.region) = local.host_vnet_cidr },
    { for index, region in local.other_regions : region => cidrsubnet(var.network_cidr, 6, index) },
  )
  job_subnet_cidrs = { for region, cidr in local.job_vnet_cidrs : region => cidrsubnet(cidr, 1, 1) }
  # Where a job VM can send from: the home job subnet, and the whole VNet of
  # each other job region, so moving a job subnet inside its VNet opens
  # nothing on the host or the edge.
  job_source_ranges = concat([local.job_subnet_cidrs[var.region]], [for region in local.other_regions : local.job_vnet_cidrs[region]])
}

resource "azurerm_virtual_network" "host" {
  name                = "${local.id}-host"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  address_space       = [local.host_vnet_cidr]
  tags                = local.tags
}

resource "azurerm_subnet" "host" {
  name                            = "host"
  resource_group_name             = azurerm_resource_group.arena.name
  virtual_network_name            = azurerm_virtual_network.host.name
  address_prefixes                = [local.host_cidr]
  default_outbound_access_enabled = false
  # The shared NFS share admits only the cluster's subnets, through this
  # endpoint, and the host's Blob traffic skips the NAT gateway.
  service_endpoints = ["Microsoft.Storage"]
}

# The job VNets of the regions other than the home one.
resource "azurerm_virtual_network" "job_region" {
  for_each = toset(local.other_regions)

  name                = "${local.id}-${each.key}"
  resource_group_name = azurerm_resource_group.arena.name
  location            = each.key
  address_space       = [local.job_vnet_cidrs[each.key]]
  tags                = local.tags
}

# Both peerings wait for every subnet association: Azure can refuse a peering
# while a subnet in either VNet is changing, and azurerm doesn't retry it.
resource "azurerm_virtual_network_peering" "host_to_job_region" {
  for_each = azurerm_virtual_network.job_region

  name                         = "host-to-${each.key}"
  resource_group_name          = azurerm_resource_group.arena.name
  virtual_network_name         = azurerm_virtual_network.host.name
  remote_virtual_network_id    = each.value.id
  allow_virtual_network_access = true

  depends_on = [
    azurerm_subnet_network_security_group_association.host,
    azurerm_subnet_network_security_group_association.jobs,
    azurerm_subnet_network_security_group_association.edge,
    azurerm_subnet_nat_gateway_association.host,
    azurerm_subnet_nat_gateway_association.home_jobs,
    azurerm_subnet_nat_gateway_association.edge,
  ]
}

resource "azurerm_virtual_network_peering" "job_region_to_host" {
  for_each = azurerm_virtual_network.job_region

  name                         = "${each.key}-to-host"
  resource_group_name          = azurerm_resource_group.arena.name
  virtual_network_name         = each.value.name
  remote_virtual_network_id    = azurerm_virtual_network.host.id
  allow_virtual_network_access = true

  depends_on = [
    azurerm_subnet_network_security_group_association.host,
    azurerm_subnet_network_security_group_association.jobs,
    azurerm_subnet_network_security_group_association.edge,
    azurerm_subnet_nat_gateway_association.host,
    azurerm_subnet_nat_gateway_association.home_jobs,
    azurerm_subnet_nat_gateway_association.edge,
  ]
}

# One job subnet per job region: the home region's in the host VNet, each
# other's in its own VNet. The provisioner attaches each other region's NAT
# gateway itself; azurerm_subnet keeps no NAT gateway in its state and keeps
# the properties it doesn't manage on update, so that attachment is not drift.
# Jobs reach Blob in their region through the storage endpoint, which skips
# the NAT gateway's per-GB charge, as AWS's S3 gateway endpoint and GCP's
# private access do. It opens nothing: the shared NFS share never names a job
# subnet.
resource "azurerm_subnet" "jobs" {
  for_each = local.job_subnet_cidrs

  name                            = "jobs"
  resource_group_name             = azurerm_resource_group.arena.name
  virtual_network_name            = each.key == var.region ? azurerm_virtual_network.host.name : azurerm_virtual_network.job_region[each.key].name
  address_prefixes                = [each.value]
  default_outbound_access_enabled = false
  service_endpoints               = ["Microsoft.Storage"]
}

# The job subnets' NSGs. Their rules are separate resources, so Terraform
# leaves the provisioner's own rules alone: priorities 200 to 3999 are its,
# one allow rule per job that lets only that job's VMs reach each other.
resource "azurerm_network_security_group" "jobs" {
  for_each = local.job_vnet_cidrs

  name                = "${local.id}-jobs-${each.key}"
  resource_group_name = azurerm_resource_group.arena.name
  location            = each.key
  tags                = local.tags
}

# The provisioner's SSH and the job's k3s API from the host's pods.
resource "azurerm_network_security_rule" "jobs_from_host" {
  for_each = azurerm_network_security_group.jobs

  name                        = "from-host"
  resource_group_name         = azurerm_resource_group.arena.name
  network_security_group_name = each.value.name
  priority                    = 100
  direction                   = "Inbound"
  access                      = "Allow"
  protocol                    = "Tcp"
  source_port_range           = "*"
  source_address_prefix       = local.host_cidr
  destination_address_prefix  = "*"
  destination_port_ranges     = ["22", "6443"]
}

# Azure's default rules admit the whole VNet and its peers.
resource "azurerm_network_security_rule" "jobs_deny_network" {
  for_each = azurerm_network_security_group.jobs

  name                        = "deny-network"
  resource_group_name         = azurerm_resource_group.arena.name
  network_security_group_name = each.value.name
  priority                    = 4000
  direction                   = "Inbound"
  access                      = "Deny"
  protocol                    = "*"
  source_port_range           = "*"
  source_address_prefix       = "VirtualNetwork"
  destination_address_prefix  = "*"
  destination_port_range      = "*"
}

resource "azurerm_subnet_network_security_group_association" "jobs" {
  for_each = azurerm_subnet.jobs

  subnet_id                 = each.value.id
  network_security_group_id = azurerm_network_security_group.jobs[each.key].id
}

# The home region's NAT gateway, for the host, the edge node and the home job
# subnet. The provisioner makes each other job region's in the jobs group
# when the region's first job lands, and deletes it once the region is idle.
resource "azurerm_public_ip" "nat" {
  name                = "${local.id}-nat"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  allocation_method   = "Static"
  sku                 = "Standard"
  tags                = local.tags
}

resource "azurerm_nat_gateway" "home" {
  name                = "${local.id}-${var.region}"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  sku_name            = "Standard"
  tags                = local.tags
}

resource "azurerm_nat_gateway_public_ip_association" "home" {
  nat_gateway_id       = azurerm_nat_gateway.home.id
  public_ip_address_id = azurerm_public_ip.nat.id
}

# Each subnet's NAT gateway goes on with its public IP already attached, so
# nothing in it starts without egress.
resource "azurerm_subnet_nat_gateway_association" "host" {
  subnet_id      = azurerm_subnet.host.id
  nat_gateway_id = azurerm_nat_gateway.home.id

  depends_on = [azurerm_nat_gateway_public_ip_association.home]
}

resource "azurerm_subnet_nat_gateway_association" "home_jobs" {
  subnet_id      = azurerm_subnet.jobs[var.region].id
  nat_gateway_id = azurerm_nat_gateway.home.id

  depends_on = [azurerm_nat_gateway_public_ip_association.home]
}

# The host's and the edge's NSGs admit the jobs WireGuard from every job
# subnet, which can arrive at either since AKS puts every node behind its
# internal load balancer, and nothing else from the job networks.
resource "azurerm_network_security_group" "host" {
  name                = "${local.id}-host"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  tags                = local.tags
}

resource "azurerm_network_security_rule" "host_tunnel" {
  name                        = "jobs-tunnel"
  resource_group_name         = azurerm_resource_group.arena.name
  network_security_group_name = azurerm_network_security_group.host.name
  priority                    = 100
  direction                   = "Inbound"
  access                      = "Allow"
  protocol                    = "Udp"
  source_port_range           = "*"
  source_address_prefixes     = values(local.job_subnet_cidrs)
  destination_address_prefix  = "*"
  destination_port_range      = "51820"
}

resource "azurerm_network_security_rule" "host_deny_jobs" {
  name                        = "deny-jobs"
  resource_group_name         = azurerm_resource_group.arena.name
  network_security_group_name = azurerm_network_security_group.host.name
  priority                    = 110
  direction                   = "Inbound"
  access                      = "Deny"
  protocol                    = "*"
  source_port_range           = "*"
  source_address_prefixes     = local.job_source_ranges
  destination_address_prefix  = "*"
  destination_port_range      = "*"
}

resource "azurerm_subnet_network_security_group_association" "host" {
  subnet_id                 = azurerm_subnet.host.id
  network_security_group_id = azurerm_network_security_group.host.id
}

# The edge node's subnet. Besides the jobs WireGuard, it admits HTTPS, and 80
# for the redirect, from edge_source_ranges only, after the job subnets are
# denied: the default range holds the job VMs' addresses too. Each call
# carries an agent key, which the edge checks with Arena before it forwards
# the call.
resource "azurerm_subnet" "edge" {
  count                           = var.edge_node ? 1 : 0
  name                            = "edge"
  resource_group_name             = azurerm_resource_group.arena.name
  virtual_network_name            = azurerm_virtual_network.host.name
  address_prefixes                = [local.edge_cidr]
  default_outbound_access_enabled = false
  # The shared NFS share admits only the cluster's subnets, through this
  # endpoint.
  service_endpoints = ["Microsoft.Storage"]
}

resource "azurerm_network_security_group" "edge" {
  count               = var.edge_node ? 1 : 0
  name                = "${local.id}-edge"
  resource_group_name = azurerm_resource_group.arena.name
  location            = var.region
  tags                = local.tags
}

resource "azurerm_network_security_rule" "edge_tunnel" {
  count                       = var.edge_node ? 1 : 0
  name                        = "jobs-tunnel"
  resource_group_name         = azurerm_resource_group.arena.name
  network_security_group_name = azurerm_network_security_group.edge[0].name
  priority                    = 100
  direction                   = "Inbound"
  access                      = "Allow"
  protocol                    = "Udp"
  source_port_range           = "*"
  source_address_prefixes     = values(local.job_subnet_cidrs)
  destination_address_prefix  = "*"
  destination_port_range      = "51820"
}

resource "azurerm_network_security_rule" "edge_deny_jobs" {
  count                       = var.edge_node ? 1 : 0
  name                        = "deny-jobs"
  resource_group_name         = azurerm_resource_group.arena.name
  network_security_group_name = azurerm_network_security_group.edge[0].name
  priority                    = 110
  direction                   = "Inbound"
  access                      = "Deny"
  protocol                    = "*"
  source_port_range           = "*"
  source_address_prefixes     = local.job_source_ranges
  destination_address_prefix  = "*"
  destination_port_range      = "*"
}

resource "azurerm_network_security_rule" "edge_https" {
  count                       = var.edge_node ? 1 : 0
  name                        = "edge-https"
  resource_group_name         = azurerm_resource_group.arena.name
  network_security_group_name = azurerm_network_security_group.edge[0].name
  priority                    = 200
  direction                   = "Inbound"
  access                      = "Allow"
  protocol                    = "Tcp"
  source_port_range           = "*"
  source_address_prefixes     = var.edge_source_ranges
  destination_address_prefix  = local.edge_cidr
  destination_port_ranges     = ["80", "443"]
}

resource "azurerm_subnet_network_security_group_association" "edge" {
  count                     = var.edge_node ? 1 : 0
  subnet_id                 = azurerm_subnet.edge[0].id
  network_security_group_id = azurerm_network_security_group.edge[0].id
}

resource "azurerm_subnet_nat_gateway_association" "edge" {
  count          = var.edge_node ? 1 : 0
  subnet_id      = azurerm_subnet.edge[0].id
  nat_gateway_id = azurerm_nat_gateway.home.id

  depends_on = [azurerm_nat_gateway_public_ip_association.home]
}
