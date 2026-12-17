#!/usr/bin/env bash
# RentLens Dash app on Azure Container Apps (run from WSL/Linux in the repository root).
#   bash docker/app/azure.sh help
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
SUBSCRIPTION_ID="${AZURE_SUBSCRIPTION_ID:-f896f8e6-927d-4630-8d87-fdcead25030e}"
RG="${AZURE_RESOURCE_GROUP:-rg-dspro2-rentlens}"
LOCATION="${AZURE_LOCATION:-switzerlandnorth}"
APP="${AZURE_APP_NAME:-rentlens}"
ENVIRONMENT="${AZURE_ENVIRONMENT_NAME:-rentlens-env}"
ACR="${AZURE_REGISTRY_NAME:-rentlens$(printf '%s' "$SUBSCRIPTION_ID/$RG" | sha256sum | cut -c1-10)}"
IDENTITY="rentlens-pull"
OWNER_TAG="dspro2-rentlens"
LOCAL_IMAGE="rentlens-app"

fail() { echo "$*" >&2; exit 1; }
# Azure CLI from its Docker image; credentials stay in .azure-local/ (git-ignored).
az_() {
    if command -v az >/dev/null 2>&1; then
        az "$@" --subscription "$SUBSCRIPTION_ID"
    else
        docker run --rm -i -e AZURE_CONFIG_DIR=/azure-config -v "$ROOT/.azure-local:/azure-config" \
            mcr.microsoft.com/azure-cli:2.77.0 az "$@" --subscription "$SUBSCRIPTION_ID"
    fi
}
owned_group() {
    [[ "$(az_ group show -n "$RG" --query tags.managedBy -o tsv)" == "$OWNER_TAG" ]] ||
        fail "Abbruch: $RG gehört nicht zu diesem Deployment."
}
url() { printf 'https://%s\n' "$(az_ containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)"; }
status() {
    az_ containerapp show -g "$RG" -n "$APP" --query '{url:properties.configuration.ingress.fqdn,image:properties.template.containers[0].image,cpu:properties.template.containers[0].resources.cpu,memory:properties.template.containers[0].resources.memory,min:properties.template.scale.minReplicas,max:properties.template.scale.maxReplicas}' -o table
    az_ containerapp revision list -g "$RG" -n "$APP" --query '[].{revision:name,active:properties.active,replicas:properties.replicas,health:properties.healthState}' -o table
}
wait_ready() {
    curl --fail --silent --show-error --output /dev/null --retry 30 --retry-all-errors --retry-delay 10 \
        --connect-timeout 10 --max-time 120 "$1/_dash-layout"
    echo "Bereit: $1"
}
infra() {
    local ns
    for ns in Microsoft.App Microsoft.ContainerRegistry Microsoft.ManagedIdentity; do
        [[ "$(az_ provider show -n "$ns" --query registrationState -o tsv)" == Registered ]] ||
            az_ provider register -n "$ns" --wait -o none
    done
    if [[ "$(az_ group exists -n "$RG" -o tsv)" == true ]]; then owned_group; else
        az_ group create -n "$RG" -l "$LOCATION" --tags managedBy="$OWNER_TAG" purpose=demo -o none
    fi
    [[ -n "$(az_ containerapp env list -g "$RG" --query "[?name=='$ENVIRONMENT'].id" -o tsv)" ]] ||
        az_ containerapp env create -g "$RG" -n "$ENVIRONMENT" -l "$LOCATION" \
            --enable-workload-profiles false --logs-destination none -o none
    [[ -n "$(az_ acr list -g "$RG" --query "[?name=='$ACR'].id" -o tsv)" ]] ||
        az_ acr create -g "$RG" -n "$ACR" --sku Basic --admin-enabled false -o none
    [[ -n "$(az_ identity list -g "$RG" --query "[?name=='$IDENTITY'].id" -o tsv)" ]] || {
        az_ identity create -g "$RG" -n "$IDENTITY" -o none
        az_ role assignment create --assignee-principal-type ServicePrincipal \
            --assignee-object-id "$(az_ identity show -g "$RG" -n "$IDENTITY" --query principalId -o tsv)" \
            --role AcrPull --scope "$(az_ acr show -g "$RG" -n "$ACR" --query id -o tsv)" -o none
    }
    echo "Infrastruktur bereit: $RG / $ENVIRONMENT / $ACR"
}
push() {
    local tag="$1" server auth
    server="$(az_ acr show -g "$RG" -n "$ACR" --query loginServer -o tsv)"
    auth="$(mktemp -d)"
    # The ACR token goes through stdin into a throwaway Docker config.
    az_ acr login -n "$ACR" --expose-token --query accessToken -o tsv |
        docker --config "$auth" login "$server" -u 00000000-0000-0000-0000-000000000000 --password-stdin >/dev/null
    docker tag "$LOCAL_IMAGE:$tag" "$server/$LOCAL_IMAGE:$tag"
    docker --config "$auth" push "$server/$LOCAL_IMAGE:$tag" | tail -1
    rm -rf -- "$auth"
    IMAGE="$server/$LOCAL_IMAGE:$tag"
}
deploy() {
    local tag="${IMAGE_TAG:-}" identity_id
    if [[ -z "$tag" ]]; then
        tag="$(git rev-parse --short HEAD)-$(date -u +%Y%m%d%H%M)"
        docker build --platform linux/amd64 -f docker/app/Dockerfile -t "$LOCAL_IMAGE:$tag" .
    fi
    infra
    push "$tag"
    identity_id="$(az_ identity show -g "$RG" -n "$IDENTITY" --query id -o tsv)"
    if [[ -n "$(az_ containerapp list -g "$RG" --query "[?name=='$APP'].id" -o tsv)" ]]; then
        az_ containerapp update -g "$RG" -n "$APP" --image "$IMAGE" -o none
    else
        az_ containerapp create -g "$RG" -n "$APP" --environment "$ENVIRONMENT" --image "$IMAGE" \
            --user-assigned "$identity_id" --registry-server "${IMAGE%%/*}" --registry-identity "$identity_id" \
            --ingress external --target-port 8050 --transport auto \
            --cpu 1 --memory 2Gi --min-replicas 0 --max-replicas 1 \
            --scale-rule-name http --scale-rule-type http --scale-rule-http-concurrency 20 \
            --revisions-mode single -o none
    fi
    wait_ready "$(url)"
}

case "${1:-help}" in
    help)
        cat <<EOF
bash docker/app/azure.sh login|infra|deploy|status|url|warm|cold|start|stop|delete --yes
  deploy  Image bauen (oder IMAGE_TAG=<tag> eines lokalen rentlens-app-Images), nach ACR laden, App starten
  warm    immer 1 Instanz (kein Kaltstart, z. B. für eine Präsentation; kostet auch im Leerlauf)
  cold    0–1 Instanzen (Standard; erster Aufruf nach Pause dauert ca. 30–60 s)
  stop    alle Revisionen deaktivieren; start aktiviert die letzte wieder
  delete  löscht die ganze Ressourcengruppe $RG (App, Umgebung, Registry)
EOF
        ;;
    login)
        docker run --rm -it -e AZURE_CONFIG_DIR=/azure-config -v "$ROOT/.azure-local:/azure-config" \
            mcr.microsoft.com/azure-cli:2.77.0 az login --use-device-code --output none ;;
    infra) infra ;;
    deploy) deploy ;;
    status) owned_group; status ;;
    url) url ;;
    warm) owned_group; az_ containerapp update -g "$RG" -n "$APP" --min-replicas 1 -o none; wait_ready "$(url)" ;;
    cold) owned_group; az_ containerapp update -g "$RG" -n "$APP" --min-replicas 0 -o none; status ;;
    stop)
        owned_group
        for rev in $(az_ containerapp revision list -g "$RG" -n "$APP" --query '[?properties.active].name' -o tsv); do
            az_ containerapp revision deactivate -g "$RG" -n "$APP" --revision "$rev" -o none
        done
        echo "App gestoppt. Die Registry ($ACR, Basic) kostet weiter, bis delete läuft." ;;
    start)
        owned_group
        az_ containerapp revision activate -g "$RG" -n "$APP" -o none \
            --revision "$(az_ containerapp show -g "$RG" -n "$APP" --query properties.latestRevisionName -o tsv)"
        wait_ready "$(url)" ;;
    delete)
        [[ "${2:-}" == --yes ]] || fail "Löscht ALLE Ressourcen in $RG. Bestätigen mit: delete --yes"
        owned_group
        az_ resource list -g "$RG" --query '[].{name:name,type:type}' -o table
        az_ group delete -n "$RG" --yes ;;
    *) fail "Unbekannter Befehl. Verwende help." ;;
esac
