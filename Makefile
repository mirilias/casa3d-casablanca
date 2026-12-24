ZONE ?= twin_center_massira
GPU ?= rtx4090
PORT ?= 8080

.PHONY: help zones estimate plan live osm viewer test clean

help:
	@echo "Casa3D Pipeline — Commandes principales:"
	@echo "  make zones                   Lister les boulevards pre-configures (Maarif / CFC)"
	@echo "  make estimate ZONE=...       Estimer VRAM, poids SPZ et cout GPU Cloud"
	@echo "  make plan ZONE=...           Generer OSM 3D + scripts + viewer manifest (CPU/dry-run)"
	@echo "  make live ZONE=...           Executer tout le pipeline GPU en mode LIVE"
	@echo "  make viewer PORT=8080        Servir le visualiseur Web 3D (Spark 2.0 + OSM 3D)"
	@echo "  make test                    Lancer la suite de tests unitaires"

zones:
	PYTHONPATH=. python3 -m casa3d.cli zones

estimate:
	PYTHONPATH=. python3 -m casa3d.cli estimate --zone $(ZONE) --gpu $(GPU)

plan:
	PYTHONPATH=. python3 -m casa3d.cli run --zone $(ZONE)

live:
	PYTHONPATH=. python3 -m casa3d.cli run --zone $(ZONE) --live

osm:
	PYTHONPATH=. python3 -m casa3d.cli osm --zone $(ZONE)

viewer:
	python3 -m http.server $(PORT) --directory viewer

test:
	PYTHONPATH=. python3 -m unittest discover -s tests -v

clean:
	rm -rf runs/
