#!/bin/sh
# Container start of the broker (docker-compose.yml, D-109). Mosquitto drops root *before* it
# reads the password, ACL and TLS files, and `vehicle-server mqtt-render` writes them 0600 for
# the host user, so the broker gets its own copies that only its user can read.
set -eu
src=/mosquitto/config
run=/mosquitto/run

mkdir -p "$run"
cp "$src/passwd.plain" "$run/passwd"
cp "$src/acl" "$run/acl"
mosquitto_passwd -U "$run/passwd"
# TLS listener only (tls.conf): absent in the local/edge profile.
for f in fullchain.pem privkey.pem; do
  if [ -f "/mosquitto/certs/$f" ]; then cp "/mosquitto/certs/$f" "$run/$f"; fi
done
chown -R mosquitto:mosquitto "$run"
chmod 0700 "$run"
chmod 0600 "$run"/*

exec mosquitto -c "$src/mosquitto.conf"
