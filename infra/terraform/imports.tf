# TEMPORARY: re-adopt Unity Catalog objects after the workspace was recreated.
# They live in the metastore, so they survived; only the state entries were bound to the old workspace_id.
# Delete this file after a successful apply.

import {
  to = databricks_storage_credential.uc
  id = "${var.prefix}-credential"
}

import {
  to = databricks_external_location.uc
  id = "${var.prefix}-root"
}

import {
  for_each = local.envs
  to       = databricks_catalog.env[each.key]
  id       = "${var.prefix}_${each.key}"
}

import {
  for_each = local.envs
  to       = databricks_schema.main[each.key]
  id       = "${var.prefix}_${each.key}.${var.prefix}"
}

import {
  for_each = local.envs
  to       = databricks_volume.raw[each.key]
  id       = "${var.prefix}_${each.key}.${var.prefix}.raw"
}

import {
  for_each = local.envs
  to       = databricks_volume.checkpoints[each.key]
  id       = "${var.prefix}_${each.key}.${var.prefix}.checkpoints"
}

import {
  for_each = local.envs
  to       = databricks_grants.catalog[each.key]
  id       = "catalog/${var.prefix}_${each.key}"
}
