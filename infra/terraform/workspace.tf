data "azurerm_client_config" "me" {}

locals {
  envs   = toset(var.environments)
  suffix = substr(md5(data.azurerm_client_config.me.subscription_id), 0, 5)
  short  = { dev = "dev", staging = "stg", prod = "prd" }
}

resource "azurerm_resource_group" "this" {
  name     = "rg-${var.prefix}"
  location = var.location
  tags     = var.tags
}

resource "azurerm_databricks_workspace" "this" {
  name                        = "dbw-${var.prefix}"
  resource_group_name         = azurerm_resource_group.this.name
  location                    = azurerm_resource_group.this.location
  sku                         = "premium" # needed for Key Vault-backed scopes and Unity Catalog
  managed_resource_group_name = "rg-${var.prefix}-dbw-managed"
  # default_storage_firewall_enabled requires a vNet-injected workspace (custom_parameters.virtual_network_id + subnets).
  # Unity Catalog storage access goes through the access connector in catalog.tf instead.
  custom_parameters { no_public_ip = true }
  tags = var.tags
}
