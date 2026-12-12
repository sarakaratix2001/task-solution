# GitHub Actions identity (created in Entra ID by ../setup_ci_identity.sh) inside the workspace
variable "ci_principal" {
  description = "Application (client) ID of the GitHub Actions identity; empty = not created yet"
  type        = string
  default     = ""
}

resource "databricks_service_principal" "ci" {
  count                = var.ci_principal == "" ? 0 : 1
  application_id       = var.ci_principal
  display_name         = "${var.prefix}-github-actions"
  allow_cluster_create = true
  workspace_access     = true
}

data "databricks_group" "admins" {
  count        = var.ci_principal == "" ? 0 : 1
  display_name = "admins"
}

# One-person project: admin. In a team: CAN_MANAGE on the bundle folder and jobs only.
resource "databricks_group_member" "ci_admin" {
  count     = var.ci_principal == "" ? 0 : 1
  group_id  = data.databricks_group.admins[0].id
  member_id = databricks_service_principal.ci[0].id
}

# Jobs deployed by CI may read the Kaggle secrets
resource "databricks_secret_acl" "ci_read" {
  for_each   = var.ci_principal == "" ? toset([]) : local.envs
  scope      = databricks_secret_scope.env[each.key].name
  principal  = var.ci_principal
  permission = "READ"
  depends_on = [databricks_service_principal.ci]
}
