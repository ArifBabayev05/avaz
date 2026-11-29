#!/bin/bash
# Point every azcall-train VM's "allow-ssh-owner" NSG rule at this machine's current public IP.
AZ=~/.azure-cli-venv/bin/az
IP=$(curl -s --max-time 10 https://api.ipify.org)
[ -n "$IP" ] || { echo "could not detect public IP"; exit 1; }
for nsg in $($AZ network nsg list -g azcall-train --query "[?securityRules[?name=='allow-ssh-owner']].name" -o tsv); do
  $AZ network nsg rule update -g azcall-train --nsg-name "$nsg" -n allow-ssh-owner --source-address-prefixes "$IP/32" -o none &
done
wait
echo "SSH allowed from $IP"
