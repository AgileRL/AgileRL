output "cluster_name" {
  value = aws_eks_cluster.arena.name
}

output "cluster_endpoint" {
  value = aws_eks_cluster.arena.endpoint
}

output "cluster_id" {
  value = aws_eks_cluster.arena.name
}

output "context" {
  value = aws_eks_cluster.arena.name
}

output "region" {
  value = var.region
}

output "vpc_id" {
  value = aws_vpc.arena.id
}

output "storage_class_name" {
  value = var.provision_shared_filesystem ? "arena-shared" : null
}

output "efs_file_system_id" {
  value = one(aws_efs_file_system.arena[*].id)
}

output "storage_endpoint" {
  value = var.storage_endpoint
}

output "storage_bucket" {
  value = aws_s3_bucket.arena_data.bucket
}

output "storage_access_key_id" {
  value = aws_iam_access_key.storage.id
}

output "storage_secret_access_key" {
  value     = aws_iam_access_key.storage.secret
  sensitive = true
}

output "worker_node_group_ids" {
  value = {
    for name, group in aws_eks_node_group.worker : name => group.node_group_name
  }
}

output "job_network" {
  description = "What the provisioner launches job VMs with, as Arena's install route takes it (aws). Null without job_vms."
  value = var.job_vms ? {
    instanceProfile = aws_iam_instance_profile.job_vm[0].name
    subnetIds       = aws_subnet.jobs[*].id
    securityGroupId = aws_security_group.job_vms[0].id
    vpcCidr         = aws_vpc.arena.cidr_block
    egress = {
      natSubnetId   = aws_subnet.arena[0].id
      routeTableIds = [aws_route_table.jobs[0].id]
    }
    regions = {
      for region, vpc in aws_vpc.job_region : region => {
        subnetIds       = [for az, subnet in aws_subnet.job_region : subnet.id if local.job_region_subnets[az].region == region]
        securityGroupId = aws_security_group.job_region[region].id
        vpcCidr         = vpc.cidr_block
        egress = {
          natSubnetId   = aws_subnet.job_region_nat[region].id
          routeTableIds = [aws_route_table.job_region[region].id]
        }
      }
    }
  } : null
}
