# RentLens-App auf Azure Container Apps

Die Dash-App (`rentml.app`) läuft als Docker-Image mit gunicorn (`rentml.wsgi:create_server()`)
auf Azure Container Apps (Consumption, Switzerland North, 1 vCPU / 2 GiB, 0–1 Instanzen).
Das Image enthält das servierte Modell `models/rent_bundle_v2.joblib` und die App-Daten aus
`data/app/` (QoLI, Kartenebenen); beides ist nicht im Git-Repo, deshalb liegt das Image in einer
privaten Azure Container Registry (Basic) und nicht öffentlich auf GHCR.

- **URL:** https://rentlens.proudgrass-82a0e33a.switzerlandnorth.azurecontainerapps.io
  (erstes Deployment 17.12.2026; aktuell: `bash docker/app/azure.sh url`)
- **Prüfen:** `python3 docker/app/check_deployment.py <URL>` testet Seiten, Adresssuche,
  Mietcheck, Vermieter-Band und Karte (Bundesplatz 1, Bern, 75 m², CHF 2'150).
- **Ressourcengruppe:** `rg-dspro2-rentlens` (App `rentlens`, Umgebung `rentlens-env`, Registry,
  Pull-Identität `rentlens-pull`); Abo wie DSPRO1.

## Bedienen

Voraussetzung: Docker läuft. Die Azure CLI läuft im Container; die Anmeldung liegt in
`.azure-local/` (git-ignoriert).

```bash
bash docker/app/azure.sh status   # URL, Image, Revisionen
bash docker/app/azure.sh warm     # 1 Instanz dauerhaft (vor einer Präsentation)
bash docker/app/azure.sh cold     # wieder 0–1 Instanzen
bash docker/app/azure.sh stop     # deaktivieren; start aktiviert wieder
bash docker/app/azure.sh deploy   # neues Image bauen, hochladen, ausrollen
bash docker/app/azure.sh login    # falls die Anmeldung abgelaufen ist (Device-Code)
```

Mit 0 Instanzen dauert der erste Aufruf nach einer Pause etwa 30 bis 60 Sekunden (Image starten,
Modell laden). Ist die Anmeldung abgelaufen, zuerst `login`.

## Kosten

- Container App: nur aktive Zeit; die monatliche Freimenge (180'000 vCPU-s, 360'000 GiB-s)
  reicht bei 1 vCPU / 2 GiB für etwa 50 aktive Stunden. `warm` rechnet auch Leerlauf ab.
- Registry Basic: etwa USD 0.17 pro Tag, auch bei gestoppter App.
- Alles entfernen: `bash docker/app/azure.sh delete --yes` (löscht die ganze Ressourcengruppe).

## Lokal testen

```bash
docker build -f docker/app/Dockerfile -t rentlens-app .
docker run --rm -p 127.0.0.1:8050:8050 rentlens-app
```
