# Job networks in the cluster's other job regions (var.regions), shaped like
# Arena's own AWS job VPCs: per region a /16 VPC, a private /19 per zone, a
# public /24 for egress, an S3 gateway endpoint and the job security group,
# peered with the cluster's VPC. Nothing here bills while idle: the provisioner
# makes the NAT gateway when a region's first job lands and removes it once
# the region is idle.

locals {
  # Each job region's /16 comes from job_regions_cidr by the region's number
  # here, so adding a region never moves another's range. Numbers are never
  # reused, and stay below 15: with network_cidr, the cluster's own VPC takes
  # its sixteenth /16.
  job_region_numbers = {
    "us-east-1"      = 0
    "us-east-2"      = 1
    "us-west-2"      = 2
    "eu-central-1"   = 3
    "ap-northeast-2" = 4
    "ca-central-1"   = 5
    "eu-west-2"      = 6
    "eu-north-1"     = 7
    "ap-northeast-1" = 8
    "ap-south-1"     = 9
    "ap-southeast-2" = 10
    "sa-east-1"      = 11
  }
  job_region_cidrs = {
    for region in var.regions : region => cidrsubnet(local.job_regions_cidr, 16 - local.job_regions_prefix_length, local.job_region_numbers[region])
    if var.job_vms && region != var.region
  }
  # Up to 6 zones per region, without opt-in zones, which offer no GPUs.
  job_region_azs = {
    for region, zones in data.aws_availability_zones.job_region :
    region => slice(zones.names, 0, min(6, length(zones.names)))
  }
  # Zone names are unique across regions.
  job_region_subnets = merge([
    for region, azs in local.job_region_azs : {
      for index, az in azs : az => { region = region, index = index }
    }
  ]...)
  job_region_host_ports = {
    for pair in setproduct(keys(local.job_region_cidrs), ["22", "6443"]) :
    "${pair[0]}-${pair[1]}" => { region = pair[0], port = tonumber(pair[1]) }
  }
}

data "aws_availability_zones" "job_region" {
  for_each = local.job_region_cidrs
  region   = each.key
  state    = "available"

  filter {
    name   = "opt-in-status"
    values = ["opt-in-not-required"]
  }
}

resource "aws_vpc" "job_region" {
  for_each             = local.job_region_cidrs
  region               = each.key
  cidr_block           = each.value
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = {
    Name = "${var.cluster_name}-jobs-${each.key}"
  }
}

resource "aws_internet_gateway" "job_region" {
  for_each = aws_vpc.job_region
  region   = each.key
  vpc_id   = each.value.id

  tags = {
    Name = "${var.cluster_name}-jobs-${each.key}"
  }
}

# One /19 per zone, numbered by the zone's place in the region's list.
resource "aws_subnet" "job_region" {
  for_each          = local.job_region_subnets
  region            = each.value.region
  vpc_id            = aws_vpc.job_region[each.value.region].id
  cidr_block        = cidrsubnet(aws_vpc.job_region[each.value.region].cidr_block, 3, each.value.index)
  availability_zone = each.key

  tags = merge(local.job_network_tags, {
    Name = "${var.cluster_name}-jobs-${each.key}"
  })
}

# The last /24 holds only the provisioner's NAT gateway.
resource "aws_subnet" "job_region_nat" {
  for_each          = aws_vpc.job_region
  region            = each.key
  vpc_id            = each.value.id
  cidr_block        = cidrsubnet(each.value.cidr_block, 8, 255)
  availability_zone = local.job_region_azs[each.key][0]

  tags = merge(local.job_egress_tags, {
    Name = "${var.cluster_name}-jobs-nat-${each.key}"
  })
}

# AWS services add routes of their own, as on the cluster's table (main.tf).
resource "aws_route_table" "job_region_nat" {
  for_each = aws_vpc.job_region
  region   = each.key
  vpc_id   = each.value.id

  tags = {
    Name = "${var.cluster_name}-jobs-nat-${each.key}"
  }

  lifecycle {
    ignore_changes = [route]
  }
}

resource "aws_route" "job_region_nat_internet" {
  for_each               = aws_route_table.job_region_nat
  region                 = each.key
  route_table_id         = each.value.id
  destination_cidr_block = "0.0.0.0/0"
  gateway_id             = aws_internet_gateway.job_region[each.key].id
}

resource "aws_route_table_association" "job_region_nat" {
  for_each       = aws_subnet.job_region_nat
  region         = each.key
  subnet_id      = each.value.id
  route_table_id = aws_route_table.job_region_nat[each.key].id
}

# Requested from the job region and accepted in the cluster's.
resource "aws_vpc_peering_connection" "job_region" {
  for_each    = aws_vpc.job_region
  region      = each.key
  vpc_id      = each.value.id
  peer_vpc_id = aws_vpc.arena.id
  peer_region = var.region

  tags = {
    Name = "${var.cluster_name}-jobs-${each.key}"
  }
}

resource "aws_vpc_peering_connection_accepter" "job_region" {
  for_each                  = aws_vpc_peering_connection.job_region
  vpc_peering_connection_id = each.value.id
  auto_accept               = true

  tags = {
    Name = "${var.cluster_name}-jobs-${each.key}"
  }
}

# The provisioner adds and removes the default route to its NAT gateway, so
# Terraform leaves the table's routes alone and adds its own as aws_route.
resource "aws_route_table" "job_region" {
  for_each = aws_vpc.job_region
  region   = each.key
  vpc_id   = each.value.id

  tags = merge(local.job_routes_tags, {
    Name = "${var.cluster_name}-jobs-${each.key}"
  })

  lifecycle {
    ignore_changes = [route]
  }
}

resource "aws_route" "job_region_to_cluster" {
  for_each                  = aws_route_table.job_region
  region                    = each.key
  route_table_id            = each.value.id
  destination_cidr_block    = aws_vpc.arena.cidr_block
  vpc_peering_connection_id = aws_vpc_peering_connection_accepter.job_region[each.key].id
}

resource "aws_route_table_association" "job_region" {
  for_each       = aws_subnet.job_region
  region         = each.value.region
  subnet_id      = each.value.id
  route_table_id = aws_route_table.job_region[local.job_region_subnets[each.key].region].id
}

# S3 skips the NAT gateway's per-GB charge, and works before it is made.
# Free.
resource "aws_vpc_endpoint" "job_region_s3" {
  for_each          = aws_vpc.job_region
  region            = each.key
  vpc_id            = each.value.id
  service_name      = "com.amazonaws.${each.key}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.job_region[each.key].id]
}

# The same rules as the cluster region's job VM group (jobs.tf), with SSH
# and the K3s API from the cluster's VPC over the peering.
resource "aws_security_group" "job_region" {
  for_each    = aws_vpc.job_region
  region      = each.key
  name        = "${var.cluster_name}-job-vms"
  description = "Arena job VMs: all traffic within the group, SSH and k3s from the cluster VPC"
  vpc_id      = each.value.id
  tags        = local.job_network_tags
}

resource "aws_vpc_security_group_ingress_rule" "job_region_self" {
  for_each                     = aws_security_group.job_region
  region                       = each.key
  security_group_id            = each.value.id
  referenced_security_group_id = each.value.id
  ip_protocol                  = "-1"
}

resource "aws_vpc_security_group_egress_rule" "job_region_self" {
  for_each                     = aws_security_group.job_region
  region                       = each.key
  security_group_id            = each.value.id
  referenced_security_group_id = each.value.id
  ip_protocol                  = "-1"
}

resource "aws_vpc_security_group_egress_rule" "job_region_out" {
  for_each          = aws_security_group.job_region
  region            = each.key
  security_group_id = each.value.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}

resource "aws_vpc_security_group_ingress_rule" "job_region_from_host" {
  for_each          = local.job_region_host_ports
  region            = each.value.region
  security_group_id = aws_security_group.job_region[each.value.region].id
  cidr_ipv4         = aws_vpc.arena.cidr_block
  ip_protocol       = "tcp"
  from_port         = each.value.port
  to_port           = each.value.port
}
