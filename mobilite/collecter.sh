#!/bin/sh
# Télécharge les sources ouvertes dans data/brut (environ 5 Go une fois décompressées).
set -eu
cd "$(dirname "$0")/.."; mkdir -p data/brut/gps/geolife data/brut/espagne
curl -fL -o data/brut/gps/geolife.zip 'https://download.microsoft.com/download/F/4/8/F4894AA5-FDBC-481E-9285-D5F8C4C4F039/Geolife%20Trajectories%201.3.zip'
unzip -q data/brut/gps/geolife.zip -d data/brut/gps/geolife && rm data/brut/gps/geolife.zip
cd data/brut/espagne; M=https://movilidad-opendata.mitma.es
for f in nombres_gaus.csv poblacion_gaus.csv zonificacion_gaus_centroides.dbf zonificacion_gaus_centroides.shp; do
  curl -fsO "$M/zonificacion/zonificacion_GAU/$f"; done
curl -fs -o relacion.csv "$M/zonificacion/relacion_ine_zonificacionMitma.csv"
curl -fs -o airports.csv https://davidmegginson.github.io/ourairports-data/airports.csv
curl -fs -o renfe.zip https://ssl.renfe.com/gtransit/Fichero_AV_LD/google_transit.zip
curl -fs -o air.json 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/avia_par_es?format=JSON&lang=en&unit=PAS&tra_meas=PAS_CRD&time=2024-10'
seq -w 1 31 | xargs -P 3 -I{} curl -fs --retry 4 -o 202410{}_Viajes_GAU.csv.gz \
  "$M/estudios_basicos/por-GAU/viajes/ficheros-diarios/2024-10/202410{}_Viajes_GAU.csv.gz"
