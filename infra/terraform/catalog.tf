resource "databricks_storage_credential" "uc" {
  name = "${var.prefix}-credential"
  azure_managed_identity {
    access_connector_id = azurerm_databricks_access_connector.uc.id
  }
  depends_on = [azurerm_role_assignment.uc_storage]
}

resource "databricks_external_location" "uc" {
  name            = "${var.prefix}-root"
  url             = "abfss://${azurerm_storage_container.uc.name}@${azurerm_storage_account.uc.name}.dfs.core.windows.net/"
  credential_name = databricks_storage_credential.uc.name
}

# One catalog per environment: favorita_dev, favorita_prod
resource "databricks_catalog" "env" {
  for_each     = local.envs
  name         = "${var.prefix}_${each.key}"
  storage_root = "${databricks_external_location.uc.url}${each.key}"
  comment      = "Favorita forecasting - ${each.key}"
  properties   = { environment = each.key, managed_by = "terraform" }
}

resource "databricks_schema" "main" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = var.prefix
}

# Bronze layer: Delta tables loaded from the raw CSVs, plus job_log
resource "databricks_schema" "bronze" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = "bronze"
  comment      = "Raw CSVs as Delta tables"
}

resource "databricks_schema" "silver" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = "silver"
  comment      = "Cleaned, typed tables built from bronze"
}

resource "databricks_schema" "gold" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = "gold"
  comment      = "Business-level tables and features built from silver"
}

# Charts of the EDA (its notebook and job are on the branch eda)
resource "databricks_schema" "eda" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = "eda"
  comment      = "Charts of the exploratory data analysis"
}

resource "databricks_schema" "preprocessing" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = "preprocessing"
  comment      = "Features, train-test split and prepared data for the models"
}

resource "databricks_schema" "results" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = "results"
  comment      = "Forecasts, registered models and their charts"
}

resource "databricks_schema" "evaluation" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  name         = "evaluation"
  comment      = "Scores of all models"
}

# Landing zone for the CSV files
resource "databricks_volume" "raw" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  schema_name  = databricks_schema.main[each.key].name
  name         = "raw"
  volume_type  = "MANAGED"
}

# Auto Loader checkpoints (which files were already ingested)
resource "databricks_volume" "checkpoints" {
  for_each     = local.envs
  catalog_name = databricks_catalog.env[each.key].name
  schema_name  = databricks_schema.main[each.key].name
  name         = "checkpoints"
  volume_type  = "MANAGED"
}

data "databricks_current_user" "me" {}

resource "databricks_grants" "catalog" {
  for_each = local.envs
  catalog  = databricks_catalog.env[each.key].name

  # prod: every user can read tables, charts and models. All other catalogs: only you
  # MANAGE: you can also rename, move and delete the tables that the jobs created
  grant {
    principal  = each.key == "prod" ? "account users" : data.databricks_current_user.me.user_name
    privileges = each.key == "prod" ? ["USE_CATALOG", "USE_SCHEMA", "SELECT", "READ_VOLUME", "EXECUTE"] : ["ALL_PRIVILEGES", "MANAGE"]
  }

  # GitHub Actions identity: deploys and runs the jobs
  dynamic "grant" {
    for_each = var.ci_principal == "" ? [] : [var.ci_principal]
    content {
      principal  = grant.value
      privileges = ["ALL_PRIVILEGES"]
    }
  }
}

output "catalogs" {
  value = { for k, c in databricks_catalog.env : k => c.name }
}

output "raw_volumes" {
  value = { for k, v in databricks_volume.raw : k => "/Volumes/${v.catalog_name}/${v.schema_name}/raw" }
}
