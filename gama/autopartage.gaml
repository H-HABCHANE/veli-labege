/**
 * Autopartage de VELI autour de Labège : même modèle que src/simulation.py, réécrit pour GAMA.
 * Les temps de trajet et les utilités viennent de data/gama (src/exporter_gama.py). Chaque répétition tire ses
 * propres habitants présents, horaires et préférences : la comparaison avec Python ne partage aucun tirage.
 */
model autopartage

global {
    string dossier <- "../data/gama/";
    float presence <- 0.25;                 // la liste contient trois fois la population active, 0,75 / 3
    int places <- 16;
    int servis <- 0;
    int refus <- 0;
    int detours <- 0;
    float minute <- 0.0;
    float step <- 1 #mn;
    matrix<float> roule;
    list<station> stations;
    geometry shape <- rectangle(14000, 14000);

    float gumbel { return -ln(-ln(rnd(0.000001, 0.999999))); }

    init {
        matrix s <- matrix(csv_file(dossier + "stations.csv", ",", float, false));
        loop i from: 0 to: s.rows - 1 {
            create station {
                location <- {float(s[0, i]), float(s[1, i])};
                stock <- int(s[2, i]);
            }
        }
        stations <- list(station);
        roule <- matrix<float>(csv_file(dossier + "conduite.csv", ",", float, false));
        matrix h <- matrix(csv_file(dossier + "habitants.csv", ",", float, false));
        loop i from: 0 to: h.rows - 1 {
            if flip(presence) {
                // colonnes : x, y, u voiture, u bus, u vélo, u marche, u VELI, durée VELI, accès, a, b
                float arrivee <- min(660.0, max(390.0, gauss(525.0, 39.0)));
                float depart <- min(1260.0, max(900.0, arrivee + gauss(534.0, 42.0)));
                list<float> u <- [2, 3, 4, 5] collect (float(h[each, i]) + gumbel());
                float u_veli <- float(h[6, i]);
                bool matin <- u_veli + gumbel() > max(u);
                bool en_bus <- (u index_of max(u)) = 1;
                bool soir <- u_veli + gumbel() > float(h[3, i]) + gumbel();
                if matin or (en_bus and soir) {
                    create habitant {
                        location <- {float(h[0, i]), float(h[1, i])};
                        a <- int(h[9, i]);
                        b <- int(h[10, i]);
                        float duree <- float(h[7, i]);
                        float acces <- float(h[8, i]);
                        veut_matin <- matin;
                        veut_soir <- soir;
                        venu_en_bus <- en_bus;
                        t_matin <- arrivee - duree + acces;
                        t_soir <- depart + duree - acces - roule[b, a];
                    }
                }
            }
        }
    }

    reflex horloge { minute <- minute + 1; }
}

species station {
    int stock;
    aspect base {
        draw circle(60 + 12 * stock) color: stock = 0 ? #red : #seagreen;
        draw string(stock) color: #black at: location + {0, -120};
    }
}

species habitant {
    int a;
    int b;
    bool veut_matin;
    bool veut_soir;
    bool venu_en_bus;
    bool venu_en_veli <- false;
    float t_matin;
    float t_soir;

    action demander(int de, int vers) {
        if stations[de].stock = 0 {
            refus <- refus + 1;
            return false;
        }
        stations[de].stock <- stations[de].stock - 1;
        servis <- servis + 1;
        create vehicule {
            cible <- vers;
            location <- stations[de].location;
            fin <- minute + roule[vers, de];
        }
        return true;
    }

    reflex matin when: veut_matin and minute >= t_matin {
        veut_matin <- false;
        venu_en_veli <- bool(demander(a, b));
    }

    reflex soir when: veut_soir and minute >= t_soir {
        veut_soir <- false;
        if venu_en_veli or venu_en_bus { do demander(b, a); }
    }

    aspect base { draw circle(35) color: #steelblue; }
}

species vehicule {
    int cible;
    float fin;

    reflex rendre when: minute >= fin {
        if stations[cible].stock < places {
            stations[cible].stock <- stations[cible].stock + 1;
            do die;
        }
        // station pleine : la plus proche qui a une place
        int de <- cible;
        cible <- (range(0, length(stations) - 1) where (stations[each].stock < places)) with_min_of (roule[each, de]);
        fin <- minute + roule[cible, de];
        detours <- detours + 1;
    }

    aspect base { draw triangle(120) color: #darkorange; }
}

experiment repetitions type: batch repeat: 60 keep_seed: false until: minute >= 1560 {
    reflex enregistrer {
        ask simulations {
            save [servis, refus, detours] to: "../data/gama/resultats.csv" format: "csv" rewrite: false header: false;
        }
    }
}

experiment carte type: gui {
    output {
        display reseau {
            species habitant aspect: base;
            species station aspect: base;
            species vehicule aspect: base;
        }
        monitor "Servis" value: servis;
        monitor "Refusés" value: refus;
    }
}
