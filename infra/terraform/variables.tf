variable "subscription_id" { type = string }

variable "location" {
  type    = string
  default = "westeurope"
}

variable "prefix" {
  type    = string
  default = "favorita"
}

variable "environments" {
  type    = list(string)
  default = ["dev", "staging", "prod"]
}

variable "tags" {
  type    = map(string)
  default = { project = "favorita", managed_by = "terraform" }
}
