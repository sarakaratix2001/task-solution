#!/usr/bin/env bash
# ONE-TIME: create the Entra ID app that GitHub Actions signs in as, with OIDC
# federated credentials (no client secret anywhere). Prints the IDs to put in GitHub.
# Usage: ./infra/setup_ci_identity.sh <github-owner>/<repo>
set -euo pipefail
REPO="${1:?usage: setup_ci_identity.sh <owner>/<repo>}"
NAME="favorita-github-actions"
APP_ID="$(az ad app list --display-name "$NAME" --query '[0].appId' -o tsv)"
[[ -z "$APP_ID" ]] && APP_ID="$(az ad app create --display-name "$NAME" --query appId -o tsv)"
az ad sp show --id "$APP_ID" -o none 2>/dev/null || az ad sp create --id "$APP_ID" -o none
for subject in "environment:dev" "environment:prod" "pull_request"; do
  name="gh-${subject//:/-}"
  az ad app federated-credential create --id "$APP_ID" --parameters "{
    \"name\": \"$name\", \"issuer\": \"https://token.actions.githubusercontent.com\",
    \"subject\": \"repo:${REPO}:${subject}\", \"audiences\": [\"api://AzureADTokenExchange\"]}" \
    -o none 2>/dev/null || echo "  ($name exists)"
done
echo
echo "AZURE_CLIENT_ID = $APP_ID"
echo "AZURE_TENANT_ID = $(az account show --query tenantId -o tsv)"
echo "Next: put ci_principal = \"$APP_ID\" into infra/terraform/terraform.tfvars and run terraform apply."
