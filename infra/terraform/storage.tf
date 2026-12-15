# ADLS Gen2 for Unity Catalog, reached through a managed identity (no keys)
resource "azurerm_storage_account" "uc" {
  name                            = "st${var.prefix}uc${local.suffix}"
  resource_group_name             = azurerm_resource_group.this.name
  location                        = azurerm_resource_group.this.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  is_hns_enabled                  = true
  min_tls_version                 = "TLS1_2"
  allow_nested_items_to_be_public = false
  tags                            = var.tags
}

resource "azurerm_storage_container" "uc" {
  name               = "unity"
  storage_account_id = azurerm_storage_account.uc.id
}

resource "azurerm_databricks_access_connector" "uc" {
  name                = "ac-${var.prefix}"
  resource_group_name = azurerm_resource_group.this.name
  location            = azurerm_resource_group.this.location
  identity { type = "SystemAssigned" }
  tags = var.tags
}

resource "azurerm_role_assignment" "uc_storage" {
  scope                = azurerm_storage_account.uc.id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = azurerm_databricks_access_connector.uc.identity[0].principal_id
}
