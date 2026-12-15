# Databricks' own Entra ID app ("AzureDatabricks", same ID in every tenant) reads the vaults
data "azuread_service_principal" "azure_databricks" {
  client_id = "2ff814a6-3304-4ab8-85cb-cd0e6f879c1d"
}

resource "azurerm_key_vault" "env" {
  for_each                   = local.envs
  name                       = "kv-${var.prefix}-${local.short[each.key]}-${local.suffix}"
  resource_group_name        = azurerm_resource_group.this.name
  location                   = azurerm_resource_group.this.location
  tenant_id                  = data.azurerm_client_config.me.tenant_id
  sku_name                   = "standard"
  rbac_authorization_enabled = true
  purge_protection_enabled   = each.key == "prod"
  soft_delete_retention_days = each.key == "prod" ? 90 : 7
  tags                       = merge(var.tags, { environment = each.key })
}

# You manage secrets in every vault
resource "azurerm_role_assignment" "kv_me" {
  for_each             = local.envs
  scope                = azurerm_key_vault.env[each.key].id
  role_definition_name = "Key Vault Secrets Officer"
  principal_id         = data.azurerm_client_config.me.object_id
}

# Databricks may read them (that is what the scope uses)
resource "azurerm_role_assignment" "kv_databricks" {
  for_each             = local.envs
  scope                = azurerm_key_vault.env[each.key].id
  role_definition_name = "Key Vault Secrets User"
  principal_id         = data.azuread_service_principal.azure_databricks.object_id
}

# One secret scope per environment, backed by that environment's vault
resource "databricks_secret_scope" "env" {
  for_each = local.envs
  name     = "${var.prefix}-${each.key}"
  keyvault_metadata {
    resource_id = azurerm_key_vault.env[each.key].id
    dns_name    = azurerm_key_vault.env[each.key].vault_uri
  }
  depends_on = [azurerm_role_assignment.kv_databricks]
}
