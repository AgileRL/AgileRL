# Jobs on VMs the operator's provisioner makes per job (job_vms): its role,
# which it gets through Pod Identity, and the private subnets, NAT gateway,
# security group and instance profile its VMs launch with in the cluster's
# region. The other job regions' networks are in job_regions.tf. Job VMs get no
# public IP. The provisioner creates, changes and deletes only resources that
# carry the managed-by tag and its name prefix (name_prefix), which Arena
# names for the cluster.

data "aws_caller_identity" "current" {
  count = var.job_vms ? 1 : 0
}

# Like main.tf's, without opt-in zones (Local and Wavelength Zones), which
# offer no GPU instances.
data "aws_availability_zones" "jobs" {
  count = var.job_vms ? 1 : 0
  state = "available"

  filter {
    name   = "opt-in-status"
    values = ["opt-in-not-required"]
  }
}

locals {
  job_zone_names = var.job_vms ? data.aws_availability_zones.jobs[0].names : []
  job_azs        = slice(local.job_zone_names, 0, min(6, length(local.job_zone_names)))
  # The provisioner's own tags (MANAGED_BY_TAG and PROVISIONER_TAG): it must
  # put them on what it creates, and may change only what carries them.
  provisioner_tags = {
    "arena:managed-by"  = "arena-byoc-provisioner"
    "arena:provisioner" = var.name_prefix
  }
  account_id = var.job_vms ? data.aws_caller_identity.current[0].account_id : ""
  # The cluster's region and the other job regions (job_regions.tf). ARNs
  # name any region, and the policy's JobRegionsOnly statement denies the
  # rest, which keeps it within IAM's size limit with every region.
  all_job_regions = concat([var.region], keys(local.job_region_cidrs))
  job_ec2_arn     = "arn:aws:ec2:*:${local.account_id}"
  # Every part of the job networks carries arena:job-network and says which
  # part it is. A launch may use only the job subnets and groups ("jobs");
  # the provisioner makes a region's NAT gateway only in its "egress" subnet
  # and changes routes only in its "routes" tables. It can't set these tags.
  job_network_tags = { "arena:job-network" = var.cluster_name, "arena:job-network-part" = "jobs" }
  job_egress_tags  = { "arena:job-network" = var.cluster_name, "arena:job-network-part" = "egress" }
  job_routes_tags  = { "arena:job-network" = var.cluster_name, "arena:job-network-part" = "routes" }
  # What the provisioner creates, by the API call that creates it. The
  # security group is each job's own, which alone lets its VMs reach each
  # other. The address and NAT gateway are a region's egress.
  job_ec2_creates = {
    CreateCapacityReservation = "capacity-reservation"
    CreateNetworkInterface    = "network-interface"
    CreatePlacementGroup      = "placement-group"
    CreateSecurityGroup       = "security-group"
    RunInstances              = "instance"
    AllocateAddress           = "elastic-ip"
    CreateNatGateway          = "natgateway"
  }
  # RunInstances also creates volumes.
  job_ec2_created_arns = [for kind in concat(values(local.job_ec2_creates), ["volume"]) : "${local.job_ec2_arn}:${kind}/*"]
}

# One /19 per zone after the public subnets' /19.
resource "aws_subnet" "jobs" {
  count             = length(local.job_azs)
  vpc_id            = aws_vpc.arena.id
  cidr_block        = cidrsubnet(aws_vpc.arena.cidr_block, 3, count.index + 1)
  availability_zone = local.job_azs[count.index]

  tags = {
    Name                                        = "${var.cluster_name}-jobs-${local.job_azs[count.index]}"
    "kubernetes.io/cluster/${var.cluster_name}" = "shared"
    # The jobs WireGuard interface's internal NLB goes here.
    "kubernetes.io/role/internal-elb" = "1"
    "arena:job-network"               = var.cluster_name
    "arena:job-network-part"          = "jobs"
  }
}

# The provisioner adds and removes the default route to the NAT gateway it
# makes in aws_subnet.arena[0] (local.job_egress), so Terraform leaves the
# table's routes alone and adds its own as aws_route.
resource "aws_route_table" "jobs" {
  count  = var.job_vms ? 1 : 0
  vpc_id = aws_vpc.arena.id

  tags = merge(local.job_routes_tags, {
    Name = "${var.cluster_name}-jobs"
  })

  lifecycle {
    ignore_changes = [route]
  }
}

# The jobs WireGuard NLB answers job VMs in the other job regions.
resource "aws_route" "jobs_to_job_region" {
  for_each                  = aws_vpc_peering_connection_accepter.job_region
  route_table_id            = aws_route_table.jobs[0].id
  destination_cidr_block    = local.job_region_cidrs[each.key]
  vpc_peering_connection_id = each.value.id
}

resource "aws_route_table_association" "jobs" {
  count          = length(local.job_azs)
  subnet_id      = aws_subnet.jobs[count.index].id
  route_table_id = aws_route_table.jobs[0].id
}

# S3, and the layers of ECR images in this region, skip the NAT gateway's
# per-GB charge. Free, and S3 works before the NAT gateway is made.
resource "aws_vpc_endpoint" "jobs_s3" {
  count             = var.job_vms ? 1 : 0
  vpc_id            = aws_vpc.arena.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.jobs[0].id]
}

# Job VMs reach each other on any port (k3s, Ray, NCCL, EFA, which needs
# both self rules). The provisioner SSHes in and reaches the k3s API from
# the host's pods, which have VPC addresses. The cluster serves one org; the
# provisioner also puts each job's VMs in a group of the job's own, as it does
# on Arena's hosted clusters, where this group has no self rules.
resource "aws_security_group" "job_vms" {
  count       = var.job_vms ? 1 : 0
  name        = "${var.cluster_name}-job-vms"
  description = "Arena job VMs: all traffic within the group, SSH and k3s from the VPC"
  vpc_id      = aws_vpc.arena.id
  tags        = local.job_network_tags
}

resource "aws_vpc_security_group_ingress_rule" "job_vms_self" {
  count                        = var.job_vms ? 1 : 0
  security_group_id            = aws_security_group.job_vms[0].id
  referenced_security_group_id = aws_security_group.job_vms[0].id
  ip_protocol                  = "-1"
}

resource "aws_vpc_security_group_egress_rule" "job_vms_self" {
  count                        = var.job_vms ? 1 : 0
  security_group_id            = aws_security_group.job_vms[0].id
  referenced_security_group_id = aws_security_group.job_vms[0].id
  ip_protocol                  = "-1"
}

resource "aws_vpc_security_group_egress_rule" "job_vms_out" {
  count             = var.job_vms ? 1 : 0
  security_group_id = aws_security_group.job_vms[0].id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}

resource "aws_vpc_security_group_ingress_rule" "job_vms_from_host" {
  for_each          = var.job_vms ? toset(["22", "6443"]) : toset([])
  security_group_id = aws_security_group.job_vms[0].id
  cidr_ipv4         = aws_vpc.arena.cidr_block
  ip_protocol       = "tcp"
  from_port         = tonumber(each.value)
  to_port           = tonumber(each.value)
}

# Job VMs call no AWS API: they pull images with the operator's registry
# login. The provisioner still launches them with a profile.
resource "aws_iam_role" "job_vm" {
  count = var.job_vms ? 1 : 0
  name  = "${var.cluster_name}-job-vm"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_instance_profile" "job_vm" {
  count = var.job_vms ? 1 : 0
  name  = "${var.cluster_name}-job-vm"
  role  = aws_iam_role.job_vm[0].name
}

resource "aws_iam_role" "provisioner" {
  count = var.job_vms ? 1 : 0
  name  = "${var.cluster_name}-provisioner"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "pods.eks.amazonaws.com" }
      Action    = ["sts:AssumeRole", "sts:TagSession"]
      Condition = {
        StringEquals = { "aws:SourceAccount" = local.account_id }
      }
    }]
  })
}

resource "aws_iam_role_policy" "provisioner" {
  count  = var.job_vms ? 1 : 0
  name   = "${var.cluster_name}-provisioner"
  role   = aws_iam_role.provisioner[0].name
  policy = data.aws_iam_policy_document.provisioner[0].json
}

# The chart's provisioner ServiceAccount in the operator's namespace.
resource "aws_eks_pod_identity_association" "provisioner" {
  count           = var.job_vms ? 1 : 0
  cluster_name    = aws_eks_cluster.arena.name
  namespace       = "arena"
  service_account = "arena-byoc-agent-provisioner"
  role_arn        = aws_iam_role.provisioner[0].arn

  depends_on = [aws_eks_addon.pod_identity]
}

# Describe, Service Quotas and the Price List have no resource-level
# permissions, so they are limited by region only. Everything else names
# resources, in the job regions only.
data "aws_iam_policy_document" "provisioner" {
  count = var.job_vms ? 1 : 0

  statement {
    sid       = "JobRegionsOnly"
    effect    = "Deny"
    actions   = ["ec2:*", "ssm:*"]
    resources = ["*"]

    condition {
      test     = "StringNotEquals"
      variable = "aws:RequestedRegion"
      values   = local.all_job_regions
    }
  }

  statement {
    sid = "Describe"
    actions = [
      "ec2:DescribeAvailabilityZones",
      "ec2:DescribeCapacityReservations",
      "ec2:DescribeImages",
      "ec2:DescribeInstanceStatus",
      "ec2:DescribeInstanceTypeOfferings",
      "ec2:DescribeInstanceTypes",
      "ec2:DescribeInstances",
      "ec2:DescribeAddresses",
      "ec2:DescribeKeyPairs",
      "ec2:DescribeNatGateways",
      "ec2:DescribeNetworkInterfaces",
      "ec2:DescribePlacementGroups",
      "ec2:DescribeRegions",
      "ec2:DescribeSecurityGroups",
      "ec2:DescribeSubnets",
      "ec2:DescribeTags",
      "ec2:DescribeVpcs",
      "servicequotas:GetAWSDefaultServiceQuota",
      "servicequotas:GetServiceQuota",
      "servicequotas:ListAWSDefaultServiceQuotas",
      "servicequotas:ListRequestedServiceQuotaChangeHistoryByQuota",
      "servicequotas:ListServiceQuotas",
    ]
    resources = ["*"]

    condition {
      test     = "StringEquals"
      variable = "aws:RequestedRegion"
      values   = local.all_job_regions
    }
  }

  statement {
    sid       = "PriceList"
    actions   = ["pricing:GetProducts"]
    resources = ["*"]
  }

  # What the calls in local.job_ec2_creates create, only with the
  # provisioner's tags.
  statement {
    sid       = "CreateTagged"
    actions   = [for action in keys(local.job_ec2_creates) : "ec2:${action}"]
    resources = local.job_ec2_created_arns

    dynamic "condition" {
      for_each = local.provisioner_tags
      content {
        test     = "StringEquals"
        variable = "aws:RequestTag/${condition.key}"
        values   = [condition.value]
      }
    }
  }

  statement {
    sid       = "TagOnCreate"
    actions   = ["ec2:CreateTags"]
    resources = local.job_ec2_created_arns

    condition {
      test     = "StringEquals"
      variable = "ec2:CreateAction"
      values   = keys(local.job_ec2_creates)
    }
  }

  # A launch uses only the job subnets and security groups, plus the AMI
  # and an optional key pair.
  statement {
    sid = "LaunchInto"
    actions = [
      "ec2:CreateNetworkInterface",
      "ec2:RunInstances",
    ]
    resources = [
      "arn:aws:ec2:*::image/*",
      "${local.job_ec2_arn}:key-pair/*",
    ]
  }

  statement {
    sid = "LaunchIntoJobNetwork"
    actions = [
      "ec2:CreateNetworkInterface",
      "ec2:RunInstances",
    ]
    resources = [
      "${local.job_ec2_arn}:subnet/*",
      "${local.job_ec2_arn}:security-group/*",
    ]

    dynamic "condition" {
      for_each = local.job_network_tags
      content {
        test     = "StringEquals"
        variable = "ec2:ResourceTag/${condition.key}"
        values   = [condition.value]
      }
    }
  }

  # A region's egress, which the provisioner makes when its first job lands
  # there and removes once the region is idle: a NAT gateway in the region's
  # egress subnet, with an address and a default route in its job route
  # tables. It makes the gateway and address with its own tags (CreateTagged)
  # and deletes only those (ManageOwn).
  statement {
    sid       = "OpenEgressInSubnet"
    actions   = ["ec2:CreateNatGateway"]
    resources = ["${local.job_ec2_arn}:subnet/*"]

    dynamic "condition" {
      for_each = local.job_egress_tags
      content {
        test     = "StringEquals"
        variable = "ec2:ResourceTag/${condition.key}"
        values   = [condition.value]
      }
    }
  }

  statement {
    sid       = "EgressRoutes"
    actions   = ["ec2:CreateRoute", "ec2:DeleteRoute", "ec2:ReplaceRoute"]
    resources = ["${local.job_ec2_arn}:route-table/*"]

    dynamic "condition" {
      for_each = local.job_routes_tags
      content {
        test     = "StringEquals"
        variable = "ec2:ResourceTag/${condition.key}"
        values   = [condition.value]
      }
    }
  }

  # A job's security group is made in its region's job VPC.
  statement {
    sid     = "CreateSecurityGroupInVpc"
    actions = ["ec2:CreateSecurityGroup"]
    resources = concat(
      [aws_vpc.arena.arn],
      [for vpc in aws_vpc.job_region : vpc.arn],
    )
  }

  # A launch may target only the provisioner's own reservations, placement
  # groups and job security groups, and a multi-node job's reservation is
  # made inside its own placement group.
  statement {
    sid     = "UseOwn"
    actions = ["ec2:CreateCapacityReservation", "ec2:CreateNatGateway", "ec2:RunInstances"]
    resources = [
      "${local.job_ec2_arn}:capacity-reservation/*",
      "${local.job_ec2_arn}:elastic-ip/*",
      "${local.job_ec2_arn}:placement-group/*",
      "${local.job_ec2_arn}:security-group/*",
    ]

    dynamic "condition" {
      for_each = local.provisioner_tags
      content {
        test     = "StringEquals"
        variable = "ec2:ResourceTag/${condition.key}"
        values   = [condition.value]
      }
    }
  }

  statement {
    sid = "ManageOwn"
    actions = [
      "ec2:AttachNetworkInterface",
      "ec2:AuthorizeSecurityGroupEgress",
      "ec2:AuthorizeSecurityGroupIngress",
      "ec2:CancelCapacityReservation",
      "ec2:DeleteNetworkInterface",
      "ec2:DeleteNatGateway",
      "ec2:DeletePlacementGroup",
      "ec2:DeleteSecurityGroup",
      "ec2:ReleaseAddress",
      "ec2:TerminateInstances",
    ]
    resources = [for kind in values(local.job_ec2_creates) : "${local.job_ec2_arn}:${kind}/*"]

    dynamic "condition" {
      for_each = local.provisioner_tags
      content {
        test     = "StringEquals"
        variable = "ec2:ResourceTag/${condition.key}"
        values   = [condition.value]
      }
    }
  }

  # The job VM images are AWS's public AMI parameters
  # (resolve:ssm:<parameter>), which RunInstances reads as the caller.
  statement {
    sid     = "PublicAmiParameters"
    actions = ["ssm:GetParameters"]
    resources = [
      "arn:aws:ssm:*::parameter/aws/service/canonical/ubuntu/server/*",
      "arn:aws:ssm:*::parameter/aws/service/deeplearning/ami/*",
    ]
  }

  statement {
    sid       = "PassJobVmRole"
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.job_vm[0].arn]

    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["ec2.amazonaws.com"]
    }
  }
}
