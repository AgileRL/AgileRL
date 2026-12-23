# Ephemeral Nebius projects

`arena clusters create` creates the managed Kubernetes cluster. Ephemeral GPU jobs do not run in that cluster's project. Each region they can be placed in needs its own project and tunnel-agent IAM, created here, before the first job.

The in-cluster provisioner service account cannot create these. Do not grant it tenant admin. Use an account that can create projects, groups, memberships, and access permits.

Create one set per hunt region. The cluster spec's `nebius.region` is one. If resource classes hunt more regions, each region needs the same set. Names match the agent chart's `provisioner.yaml` (`tunnel_agent`).

| Resource | Name | Parent |
| --- | --- | --- |
| IAM v2 project | `{name_prefix}-{region}` | tenant, in that region |
| IAM group | `arena-tunnel-agents` | the `{name_prefix}-{region}` project |
| Service account | `arena-tunnel-agent` | the `{name_prefix}-{region}` project |
| Group membership | `arena-tunnel-agent` is a member | the group |
| Access permit | role `applicationtunnel.agent`, resource id is the project id | the group |

One access permit per project. It covers every tunnel created in that project later. Do not create a permit per tunnel, and do not delete the permit when a job ends.

The provisioner service account also needs `admin` on each `{name_prefix}-{region}` project, so it can create the head VM with `arena-tunnel-agent` attached, and `viewer` on the tenant, so it can list projects, quotas and capacity. Each customer cluster has its own account and group, so no cluster's provisioner can reach another's job VMs. `{cluster}` is the cluster's cloud name:

| Resource | Name | Parent |
| --- | --- | --- |
| Service account | `arena-byoc-provisioner` | the cluster project (`nebius.project_id`, or the project named after the cluster) |
| IAM group | `{cluster}-provisioner` | tenant |
| Group membership | that service account is the only member | that group |
| Access permit | role `viewer`, resource id is the tenant id | that group |
| Access permit | role `admin`, resource id is the `{name_prefix}-{region}` project id, one per region project | that group |

Scope `admin` to the region projects. Do not add the provisioner to the tenant `admins` group. It has `viewer` on the tenant for everything else.

The provisioner signs in with an authorized key of that account. The CLI makes it with `nebius iam auth-public-key generate` and writes it to the Secret `arena-byoc-provisioner-nebius` in namespace `arena`. The key is never in Terraform state. A re-run keeps it while the Secret names this account, Nebius lists the key as active and the Secret's `config.yaml` is the profile the CLI writes; otherwise it makes a new one. If the account has keys but isn't in `{cluster}-provisioner`, another cluster may be using it, so the command stops and changes nothing about it. In a project the customer supplied, it checks this before it builds anything. There, `arena clusters destroy` leaves such an account alone and names it. Otherwise it deletes the keys, the account and then the group, and a project Arena made goes with them.

Every `arena clusters create` ends by checking that access from the running provisioner, once the operator is connected. It restarts the provisioner when the check still fails after two minutes, or when the account has another active key the pod may be using, and then checks again. Once the check passes, it deletes every key on the account except the one in the Secret. If it fails, or someone else's run changed the Secret's key meanwhile, the command exits non-zero and the keys stay. The check can't see the `admin` permits, because the `viewer` one is enough for what it reads. So the CLI makes the `admin` permits first.

A hosted cluster's provisioner uses the tenant's shared group `arena-byoc-provisioners` instead. Customer clusters made before module 1.5.0 used it too, and leave it when `arena clusters create` runs again.

This project is not the managed-Kubernetes project (`nebius.project_id`, Terraform `var.cluster_name`) and not the storage project. Leave both of those, and the experiment bucket, as they are.

## What the provisioner still creates

Inside `{name_prefix}-{region}`, once the table above exists:

- VPC network `arena` and subnet `arena`, when the project has no subnet. Nebius gives the network a private `/13` pool that depends on the region, and the subnet takes its range from that pool
- One unnamed tunnel per job, label `byoc-job=byoc-job-{job_id}`
- The k3s VMs and the shared filesystem

Boot disks use public image families in `project-e00public-images`: `ubuntu24.04-driverless` on the head, `ubuntu24.04-cuda13.0` on GPU and server nodes. Nothing to create for those.

## What that service account cannot do

Listing works. Creating these does not, and IAM returns `PermissionDenied`:

- IAM projects. IAM v1 (`iam project`, removed by Nebius on 16 Dec 2026) denied `create` on the tenant; the provisioner uses IAM v2 (`iam v2 project`) for every project call. The provisioner looks it up with `iam v2 project get-by-name --parent-id <tenant> --name {name_prefix}-{region}`. `{name_prefix}` is the spec's `nebius.name_prefix`, which Arena names for the cluster.
- IAM groups. `iam group create` in the project is denied.
- Group memberships. `iam group-membership create` on the group is denied. The list command is `iam group-membership list-members`, and the JSON key is `memberships` (not `items`). The member id is `spec.member_id`.
- Access permits. `iam access-permit create` on the group is denied. `iam access-permit list --parent-id <group>` works. The JSON key is `items`. An empty list is `{}` with that key omitted. The provisioner only checks that the project permit exists. If it is missing, the job fails with `tunnel agent group … has no applicationtunnel.agent access permit on project …`.
- VMs with a service account attached. Without project `admin`, creating the head VM with `arena-tunnel-agent` returns Compute `PermissionDenied` with an empty resource id. Tenant `editor` is not enough. The `admin` permit above fixes this.

The same account can list those resources, create the network and subnet, create tunnels, and create VMs that have no service account. Subnet CIDR comes back on `status.ipv4_private_cidrs`. Tunnels reject `--name` (`name is not supported: tunnel is an unnamed resource`); identify them by the `byoc-job` label.

A preemptible GPU VM needs `follows_spot_price` and `recovery_policy = FAIL`. `RECOVER` is rejected. The head VM is not preemptible. That stays in the provisioner, not in this command.
