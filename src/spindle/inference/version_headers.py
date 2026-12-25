"""Headers between rollout workers and the servers that resolve policy versions."""

WEIGHT_VERSION_START_HEADER = "x-spindle-weight-version-start"
WEIGHT_VERSION_END_HEADER = "x-spindle-weight-version-end"
# Sent by workers that read the served version from headers instead of the body.
ACCEPT_VERSION_HEADERS_HEADER = "x-spindle-accept-version-headers"
# On a 409 when the replica has not staged the requested version.
ADAPTER_MISSING_HEADER = "x-spindle-adapter-missing"
