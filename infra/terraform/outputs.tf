output "databricks_host" { value = "https://${azurerm_databricks_workspace.this.workspace_url}" }
output "key_vaults" { value = { for k, v in azurerm_key_vault.env : k => v.name } }
output "secret_scopes" { value = { for k, s in databricks_secret_scope.env : k => s.name } }
