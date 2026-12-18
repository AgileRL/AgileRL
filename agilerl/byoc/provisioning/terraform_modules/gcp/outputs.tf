output "cluster_name" {
  value = google_container_cluster.arena.name
}

output "cluster_id" {
  value = google_container_cluster.arena.id
}

output "context" {
  description = "The kubeconfig context gcloud container clusters get-credentials writes."
  value       = "gke_${var.project_id}_${var.region}_${google_container_cluster.arena.name}"
}

output "region" {
  value = var.region
}

output "project_id" {
  value = var.project_id
}

output "storage_bucket" {
  value = google_storage_bucket.arena_data.name
}

output "storage_access_key_id" {
  description = "HMAC key of the data service account, for the S3-compatible GCS endpoint."
  value       = google_storage_hmac_key.storage.access_id
}

output "storage_secret_access_key" {
  value     = google_storage_hmac_key.storage.secret
  sensitive = true
}

output "job_network" {
  description = "The job network, as Arena's install route takes it (gcp): the provisioner's service account and the agent values' provisioner.gcp.sharedProject."
  value = {
    provisionerServiceAccount = google_service_account.provisioner.email
    jobServiceAccount         = google_service_account.job_vm.email
    network                   = google_compute_network.arena.name
    # A region's job subnet is <subnetworkPrefix>-<region>.
    subnetworkPrefix = local.id
    networkTag       = local.network_tag
    # The provisioner opens a job region's Cloud Router and NAT,
    # <routerPrefix>-<region>, for its first job and deletes it once the
    # region is idle. The home region's is Terraform's.
    egress = {
      routerPrefix = local.id
      homeRegion   = var.region
    }
  }
}
