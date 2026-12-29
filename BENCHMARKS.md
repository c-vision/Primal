# BENCHMARKS — PrimalSolver

> Living document. Aggiornare qui a ogni giro di misura (v. **Changelog** in
> fondo). I numeri sono **misurati**, non stimati; ogni riga dichiara com'è
> stata ottenuta. La lettura qualitativa sta in
> `AiWiki/01-Projects/PrimalSolver/Knowledge/Posizionamento-Rispetto-Ai-Solver.md`.

## Verifica SOS2 della issue 37

Misurata il **2026-12-20** con Apple clang 21 a `-O2`. Il test
`T369` risolve lo stesso modello prima e dopo l'aggiunta della riga
ridondante `x0 + x1 + x2 >= 0` e controlla obiettivo, stato e supporto.

| Caso | Build precedente | Build corretta | Valore atteso |
|---|---:|---:|---:|
| Tre binarie, senza riga | 200 | 200 | 200 |
| Tre binarie, con riga ridondante | 100 | 200 | 200 |
| Costi 10, 3, 1 e ordine di inserimento invertito | 10 | 13 | 13 |
| Due membri non adiacenti fissati a 1 | Dichiarato ottimo | Inammissibile | Inammissibile |

[Issue #37](https://github.com/c-vision/Primal/issues/37) ·
[Regola di branching SOS](algorithms/mixed_integer_optimization.md#branching-rule)

## CVXPY end-to-end

Misurato il **2026-12-05** con CVXPY 1.9.4, l'adattatore distribuito in
`primalsolver` 0.1.11 (motore C 0.1.8) e Clarabel 0.11.1, a un thread.
Due serie da 21 prove per solver, ruotando l'ordine dei solver. Ogni prova
parte da un nuovo oggetto `Problem`, poi aggiorna un `Parameter` e
risolve di nuovo lo stesso oggetto. I tempi sono espressi in ms e
riportano la mediana delle due mediane.

| Modello | Solve | Solver | Totale | Compilazione CVXPY | Caricamento | Solve nativa | Recupero |
|---|---|---|---:|---:|---:|---:|---:|
| LP, 2 variabili | Primo | Primal | **1.148** | 1.033 | 0.050 | 0.010 | 0.015 |
| LP, 2 variabili | Primo | Clarabel | 1.194 | 1.057 | — | 0.017 | — |
| LP, 2 variabili | Parametro cambiato | Primal | **0.284** | 0.187 | 0.045 | 0.008 | 0.014 |
| LP, 2 variabili | Parametro cambiato | Clarabel | 0.288 | 0.186 | — | 0.017 | — |
| QP + 40 EXP, 8 coordinate | Primo | Primal compatto | **1.951** | 1.634 | 0.182 | 0.011 | 0.067 |
| QP + 40 EXP, 8 coordinate | Primo | Clarabel | 2.018 | 1.584 | — | 0.243 | — |
| QP + 40 EXP, 8 coordinate | Primo | Primal generico | 3.306 | 1.601 | 0.285 | 1.157 | 0.025 |
| QP + 40 EXP, 8 coordinate | Parametro cambiato | Primal compatto | **0.529** | 0.226 | 0.180 | 0.010 | 0.060 |
| QP + 40 EXP, 8 coordinate | Parametro cambiato | Clarabel | 0.635 | 0.258 | — | 0.249 | — |
| QP + 40 EXP, 8 coordinate | Parametro cambiato | Primal generico | 1.768 | 0.232 | 0.263 | 1.183 | 0.022 |

Il tempo totale inizia alla chiamata `Problem.solve`. I trattini
indicano fasi per cui il driver Clarabel non pubblica un tempo separato.
Il driver Primal ricarica il modello nativo a ogni chiamata. Entrambi
riusano la compilazione CVXPY nei solve parametrizzati. La riga Primal
generico usa `compact_exp=False` sullo stesso pacchetto. Il caricamento
compatto passa da 168 variabili e 120 righe a 90 variabili e 40 righe,
abilitando il Newton ridotto a 8 coordinate. Ciascuna serie conferma il
vantaggio sul QP esponenziale dopo il cambio di parametro.

Il controllo sul modello originale richiede un ottimo e verifica entro
`1e-8` il residuo primale (massimo `1.55e-9`) e lo scarto scalato
dall'ottimo analitico (massimo `2.80e-9`). Sul QP esponenziale verifica
anche stazionarietà, appartenenza al cono duale e complementarità. Il
massimo difetto KKT è `3.34e-15` per il compatto, `8.79e-9` per il
generico e `1.72e-9` per Clarabel. Gli argomenti sono accoppiati con
segno opposto, quindi l'ottimo è in `x=0` e il Newton ridotto termina
al punto iniziale.
[Formulazione e recupero dei duali](algorithms/exponential_cone.md#preserving-the-reduced-formulation-in-cvxpy)

Eseguire il comando dal checkout del
[pacchetto Python](https://github.com/c-vision/primalsolver)
con l'extra `cvxpy` installato.

```sh
OPENBLAS_NUM_THREADS=1 python tools/bench_cvxpy.py --runs 21
```

## Verifica delle interfacce di modellazione

Verifica funzionale del **2026-12-05** con il motore 0.1.8. I test usano
modelli con soluzione analitica e controllano i valori e gli stati restituiti
al linguaggio di modellazione.

| Interfaccia | Ambiente | Controlli |
|---|---|---|
| JuMP | Julia 1.13.2, JuMP 1.32.1, JLL 0.1.8+0 | 42/42 controlli, inclusi un SDP 3×3 con duale analitico e i KKT di un modello EXP + SOC ruotato (soglia `1e-8`, gap assoluto `7.57e-9`) |
| MOI, vincoli PSD | MOI 1.56.0 | 33 casi passati con le soglie documentate nel test. Un SDP 2×2 raggiunge il limite di iterazioni ed è escluso |
| YALMIP | GNU Octave 8.4, commit YALMIP `0a646b2` | LP, QP, MILP, SOCP e SDP, con duali lineari, SOC e PSD. Verificati anche inammissibilità e illimitatezza |
| AMPL | AMPL base `20261111`, amplpy 0.18.1, commit AMPL MP `3ae1c3c` | LP, QP, QCQP, MILP, SOC, SOC ruotato ed EXP. Verificati obiettivi, duali delle righe, inammissibilità e illimitatezza |

I confronti di coordinate MOI usano soglie specifiche per sette casi SDP
a rango ridotto. Le tolleranze del solver restano quelle dichiarate sul
modello. Per riprodurre le verifiche vedere [Julia](julia/README.md),
[YALMIP](integrations/yalmip/README.md) e [AMPL](integrations/ampl/README.md).

## Pilota Large SOCP Mittelmann

Misura del **2026-12-16** su Apple Silicon, macOS 27.2.1, con Primal
0.1.8 compilato con Apple clang 21.0.0 `-O2` e Clarabel 0.11.1.
Prima passata sulle cinque istanze con più colonne nella
[tabella Mittelmann del 2026-10-26](https://plato.asu.edu/ftp/socp.html).
Le dimensioni qui sotto sono quelle dei CBF originali. I due file
`db-*` rappresentano parte dei coni direttamente nelle righe del
modello, quindi le loro dimensioni differiscono dalla tabella ufficiale.

Ogni solver gira in un processo isolato, con un thread, a `1e-8`, con
60 s impostati nel solver, 90 s di parete e 8 GiB di RSS per processo.
Per Primal il tempo di solve copre `PRIMAL_optimize`, incluso
l'assemblaggio conico. Per Clarabel il setup include la conversione
allo standard form e la costruzione del solver. I tempi di solve
e di parete sono misure distinte. La parete comprende anche lettura,
setup, verifiche e scrittura dei vettori, quando disponibili.

`tools/mittelmann_socp.py` usa gli stessi CBF per i due solver.
Prima del solve confronta il modello caricato da Primal con una
lettura indipendente. Dopo il solve verifica sul CBF la fattibilità
primale e duale, la stazionarietà, la complementarità, il gap e
l'obiettivo riportato. Un ottimo richiede tutti gli errori scalati
entro `1e-8`. Una vittoria di tempo richiede tre prove alternate con
ottimi verificati e obiettivi equivalenti per entrambi i solver.
[Comando e criteri di verifica](docs/mittelmann.md#large-socp)

### Esiti

Una prova seriale per solver e istanza. Clarabel verifica due ottimi su
cinque. Primal completa il caricamento e il confronto del modello su
tutti e cinque, poi raggiunge un limite durante `PRIMAL_optimize`.
In questa passata nessuna istanza ha un ottimo verificato in entrambi.

| Istanza | Variabili × righe CBF | Coefficienti di A | Coni SOC | Esito Primal | Setup Clarabel (s) | Solve Clarabel (s) | Esito Clarabel | KKT max Clarabel |
|---|---:|---:|---:|---|---:|---:|---|---:|
| db-joint-soerensen | 1,478,669 × 1,978,142 | 5,598,876 | 145,680 | limite 90 s | 2.400 | 46.220 | NumericalError | — |
| chainsing-50000-1 | 649,976 × 499,982 | 899,966 | 149,994 | limite 90 s | 0.588 | 1.605 | ottimo verificato | `3.85e-09` |
| db-plate-yield-line | 330,508 × 502,278 | 1,325,048 | 73,446 | limite 90 s | 0.525 | 7.419 | Solved, KKT fuori tolleranza | `1.39e-03` |
| chainsing-50000-2 | 499,985 × 399,988 | 749,975 | 99,997 | limite 8 GiB | 0.521 | 4.123 | ottimo verificato | `8.38e-09` |
| chainsing-50000-3 | 349,991 × 299,992 | 599,981 | 49,999 | limite 8 GiB | 0.315 | 2.698 | AlmostSolved, KKT fuori tolleranza | `7.21e-08` |

L'errore dominante di `db-plate-yield-line` è la complementarità
scalata. Gli obiettivi verificati di Clarabel per `chainsing-50000-1`
e `chainsing-50000-2` sono rispettivamente `1513.4129940621574` e `1513.4129214924367`.
Le altre 13 istanze del corpus sono fuori da questa prima passata.

| Istanza | Lettura Primal (s) | Controllo modello Primal (s) | Parete Primal (s) | Parete Clarabel (s) | RSS Primal (GiB) | RSS Clarabel (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| db-joint-soerensen | 1.213 | 1.601 | 90.062 | 49.461 | 2.17 | 3.58 |
| chainsing-50000-1 | 0.227 | 1.000 | 90.013 | 2.546 | 0.57 | 1.02 |
| db-plate-yield-line | 0.257 | 0.540 | 90.023 | 8.301 | 1.07 | 0.90 |
| chainsing-50000-2 | 0.163 | 0.607 | 55.479 | 4.939 | 8.01 | 0.81 |
| chainsing-50000-3 | 0.117 | 0.318 | 46.280 | 3.281 | 8.01 | 0.61 |

Il controllo del budget RSS è a campionamento. Il picco registrato
può superare di poco il limite prima che il supervisore fermi il processo.

### Caricamento e assemblaggio

Il caricatore CBF al commit `d8e6ae5` raggiungeva il limite di 90 s
durante la lettura di `db-joint-soerensen`, `chainsing-50000-1` e
`db-plate-yield-line`. La build misurata costruisce la matrice dai
coefficienti presenti e visita i gruppi conici in ordine. Anche
l'assemblaggio di `E` e `G` visita i soli coefficienti memorizzati.
Su `db-joint-soerensen` la lettura è scesa a 1,21 s. Una sonda con
traccia ha raggiunto la prima iterazione del punto interno sullo
stesso modello.
[Assemblaggio e limiti del percorso SOCP](algorithms/socp.md#costs-and-numerical-limits)

### Profilo di chainsing-50000-3

Una sonda separata sul commit `bc9fb2d` ha campionato la prima
iterazione per due secondi. Tutti i 182 stack del thread del solve
passano per `splu_factor_impl`, il fallback LU sparso.
Forzando direttamente la LU con `GMB_NO_NT=1`, il processo
raggiunge ancora 8 GiB in 50,58 s di parete, senza un ottimo.
Una build di prova con ordinamento RCM sul grafo del KKT
allineato alle incognite raggiunge il limite di memoria in
6,37 s, durante la prima iterazione. Entrambe le prove usano
`1e-8`. Il percorso predefinito resta quello della tabella.

### KKT simmetrico aumentato su chainsing

Il seguito del **2026-12-16** usa gli stessi CBF, un thread,
`1e-8` e i limiti di 60 s di parete e 8 GiB. Il caso `-3`
contiene un cono ruotato di dimensione 99.998 e il caso `-2`
uno di dimensione 50.000. Per la prova, ogni cono ampio è
rappresentato come un albero esatto di coni Lorentz, con
un'ausiliaria per la norma di ogni sottoalbero. Il KKT simmetrico
conserva le uguaglianze, riusa l'ordinamento e la struttura
simbolica LDL, e controlla il residuo del sistema senza
regolarizzazione dopo il raffinamento.

| Istanza | Dimensione KKT | Nonzeri triangolari | Parete (s) | RSS (GiB) | Errore direzione al rifiuto | Ottimo verificato |
|---|---:|---:|---:|---:|---:|---|
| chainsing-50000-3 | 937655 | 2773141 | 60.048 | 2.12 | `1.39e-4` | — |
| chainsing-50000-2 | 1260761 | 3294138 | 60.022 | 0.86 | `4.12e-6` | — |

La tabella riporta la variante con punto iniziale proiettato,
scaling NT diretto e centratura per blocco. I due processi
raggiungono il limite di tempo. Gli errori riguardano le
direzioni di Newton. Prima del rifiuto, i residui interni
primale e duale valevano rispettivamente 0,469 e 0,598 sul
caso `-3`, e 0,695 e 0,724 sul caso `-2`. Un minimo di
centratura più alto ha riprodotto gli stessi esiti.
L'albero e il routing LDL su questi
modelli restano prove locali. Il codice distribuito conserva
il layout compatto del blocco diagonale dell'ortante nel KKT
simmetrico sperimentale e alloca il workspace denso per le
uguaglianze solo quando usa le equazioni normali.

### Raffinamento di Newton su chainsing

Seconda verifica del **2026-12-16**, sui CBF originali. Una prova
per variante, con un thread, soglia `1e-8`, 60 s di parete e
8 GiB di RSS. Il prototipo mantiene il cono Lorentz di grande
dimensione e rappresenta la sua metrica NT come una diagonale
più due termini di rango uno. Due incognite interne aggiunte
al KKT permettono la fattorizzazione LDL sparsa. Il caso `-3`
ha un sistema aumentato di dimensione 899.977 con 2.199.938
nonzeri triangolari. Il caso `-2` ha dimensione 1.249.963 e
2.949.908 nonzeri.

Il raffinamento Krylov riusa la LDL regolarizzata come
precondizionatore. Vengono controllate le equazioni Newton senza
perturbazione. Con il passo comune e regolarizzazione di `1e-12`,
il raffinamento porta alcune direzioni sotto `1e-8`. Sul caso
`-3`, per esempio, riduce il residuo relativo da `1.17e-7` a
`5.50e-10`. I migliori gap misurati su iterati con entrambi i
residui di fattibilità interni entro `1e-8` sono i seguenti.

| Istanza | Residuo primale | Residuo duale | Gap relativo | Parete (s) | Picco RSS (GiB) | Ottimo verificato |
|---|---:|---:|---:|---:|---:|---|
| chainsing-50000-3 | `6.94e-11` | `1.29e-11` | `2.38e-7` | 4.328 | 0.61 | — |
| chainsing-50000-2 | `5.53e-10` | `7.82e-11` | `4.45e-6` | 5.581 | 0.85 | — |

I tempi di parete sono quelli al rifiuto della direzione, con
il ripiego LU disattivato nella sonda. I residui della tabella
appartengono agli iterati diagnostici del solver. Entrambe le
istanze restano senza un ottimo verificato sul CBF a `1e-8`.
Usando solo il predittore affine nella fase finale, entrambi i
casi arrivano a 400 iterazioni con direzioni accettate e un gap
ancora sopra soglia. L'implementazione pubblicata comprende il
residuo compensato per il raffinamento LDL e la forma stabile
della radice nel passo SOC. Il prototipo di rango due resta
una prova locale.

### Precisione della direzione e pavimento di margine su chainsing

Terza verifica del **2026-12-16**, stessi CBF, soglia `1e-8`, un
thread, 60 s e 8 GiB, con il worker che ricalcola i residui sul
modello originale. Rispetto alla seconda verifica il prototipo di
rango due cambia otto cose, tutte nel ramo QD largo:

- le direzioni di Newton si raffinano fino a `1e-11` (quattro
  cicli di GMRES) invece di fermarsi a `1e-8`; il rifiuto a `1e-8`
  resta;
- niente passo di sola centratura nella fase finale, e `sigma` non
  scende sotto `0.3`;
- i coni da tre coordinate il cui margine primale relativo
  `det(s)/s0^2` scende sotto `5e-9` vengono spostati alla testa a
  quel margine (uno spostamento di circa `2.5e-9` relativo, assorbito
  dal residuo primale che la variabile `s` porta con sé);
- il pavimento resta attivo solo finché il residuo duale è sotto
  `1e-9`.
- `sigma` non supera `0.5`: con un passo affine di `0.014` la formula di Mehrotra
  dà `sigma = 0.96`, cioè centratura quasi pura e nessun progresso;
- il passo non può far scendere la complementarità media sotto il `20%` del
  valore attuale;
- sul cono largo il margine primale relativo non scende sotto `1e-11` e quello
  duale sotto `1e-13` (prima, il recupero di bordo alzava la testa di `s` e
  `lambda` di `1e-9`, cioè di circa `4.6e-4` sul duale);
- un solve del correttore rifiutato si ripete senza termine del secondo ordine e,
  in mancanza, si usa la direzione del predittore.

La diagnosi misurata sul caso `-2` è questa. Con direzioni a `1e-8`
e passo finale di sola centratura il passo primale si riduce a
`1e-8` perché il cono largo arriva a `det(s)/s0^2 = 1e-16`; con direzioni a `1e-11` il cono largo resta
centrato (`det(s)/s0^2 = 1.8e-12`, `det(lambda)/lambda0^2 =
3.1e-12`) e il limite passa ai coni da tre coordinate, il cui margine
primale scende a `1e-12`–`4e-15` mentre quello duale resta `6e-9`.
Una scala per cono non modifica il prodotto `s0*lambda0` né i margini
relativi, quindi non aiuta.

| Istanza | Esito | Solve (s) | Obiettivo | Gap | Residuo primale | Residuo duale | Picco RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| chainsing-50000-3 | ottimo verificato | 12.330 | `1513.4129971` | `9.60e-9` | `1.15e-9` | `3.3e-19` | 0.63 |
| chainsing-50000-2 | scadenza dei 60 s | 60.0 | — | `4.3e-8` | — | — | 0.83 |

Per `-3` il verificatore indipendente misura una complementarità di
`6.75e-9` e un errore di obiettivo nullo. Su questo caso Clarabel 0.11.1
chiude con `AlmostSolved` e un errore KKT di `7.21e-8`. Il caso `-2`
non converge entro 60 s con questi parametri: il gap scende a `4.3e-8`
all'iterazione 384 e oscilla tra `4e-8` e `5e-8`; il passo primale resta
limitato dai coni da tre coordinate. Il prototipo resta una prova locale e non è nel repository: il criterio
per portarlo nel percorso predefinito richiede entrambe le istanze.

### KKT aumentato con correzione diretta

Misurato il **2026-12-19** su Apple M5 Max con Apple clang 21 a `-O2`.
Un run per istanza e solver, un thread, limite di 60 s nel solver e
60 s di parete, 8 GiB di RSS per processo. Il runner
`tools/mittelmann_socp.py --wide-kkt` abilita il percorso sperimentale
di Primal. Clarabel è alla versione 0.11.1. Per entrambi il verificatore
indipendente applica `1e-8` a tutti gli errori scalati sul CBF originale.

Il correttore del cono largo usa direttamente la trasformazione
bilanciata nel termine noto. Dopo i controlli di fattibilità e gap,
il solver verifica anche i due prodotti di complementarità. Può
proiettare i bound singleton quasi attivi e ricostruire le copie
affini a costo zero, poi ricontrolla il punto prima di pubblicarlo.

| Istanza | Solver | Esito | Solve (s) | Parete (s) | RSS (GiB) | Obiettivo | Residuo primale | Residuo duale | Complementarità | Gap relativo |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chainsing-50000-3 | Primal | ottimo verificato | 17.309 | 18.067 | 0.70 | `1513.4129875802` | `4.48e-10` | `1.44e-12` | `7.54e-09` | `3.80e-09` |
| chainsing-50000-3 | Clarabel | AlmostSolved, fuori soglia | 2.607 | 3.219 | 0.61 | `1513.4128558125` | `4.91e-09` | `1.03e-13` | `7.21e-08` | `4.72e-09` |
| chainsing-50000-2 | Primal | ottimo verificato | 44.167 | 45.400 | 0.87 | `1513.4129583309` | `5.32e-09` | `7.29e-19` | `9.98e-09` | `6.78e-09` |
| chainsing-50000-2 | Clarabel | ottimo verificato | 4.110 | 4.879 | 0.81 | `1513.4129214924` | `1.21e-09` | `1.66e-13` | `8.38e-09` | `1.13e-09` |

Il tempo di solve di Primal copre `PRIMAL_optimize`; quello di Clarabel
esclude la costruzione del solver. Il tempo di parete comprende lettura,
setup, solve e verifica. Queste misure sono un confronto a esecuzione
singola.
[Protocollo di riproduzione](docs/mittelmann.md#wide-cone-augmented-kkt) ·
[Derivazione del KKT](algorithms/socp_symmetric_kkt.md#wide-lorentz-blocks)

### Riduzione degli epigrafi ruotati

Misurata il **2026-12-19** su Apple M5 Max con Apple clang 21 a `-O2`,
Clarabel 0.11.1, un thread, tre prove seriali in ordine alternato,
60 s nel solver e di parete, 8 GiB per processo. Il runner
`tools/mittelmann_socp.py --wide-kkt` abilita il percorso di Primal.
I tempi sono mediane e le colonne RSS, residui, complementarità e gap
sono i massimi delle tre prove. Il verificatore indipendente misura
tutti gli errori sul CBF originale a `1e-8`.

Le tre istanze si riducono a 50.000 variabili con bound, 49.998
termini quadratici e 49.998 termini di quarto grado. Primal riconosce
gli epigrafi con asse fisso e le rispettive uguaglianze affini, risolve
il problema con Newton proiettato e ricostruisce il certificato
primale-duale. La riduzione si applica anche a `-1`, i cui 149.994 coni
ruotati hanno tutti dimensione tre. Se struttura o verifica rifiutano
il candidato, il solver continua con il metodo del punto interno sparso.

| Istanza | Solver | Prove verificate | Solve (s) | Parete (s) | RSS (GiB) | Obiettivo | Residuo primale | Residuo duale | Complementarità | Gap relativo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chainsing-50000-1 | Primal | 3/3 | 0.088 | 1.632 | 0.50 | `1513.4129932376` | `4.10e-17` | `1.80e-16` | `6.76e-15` | `3.30e-15` |
| chainsing-50000-1 | Clarabel | 3/3 | 1.642 | 2.649 | 1.02 | `1513.4129940622` | `3.38e-11` | `3.30e-11` | `3.85e-09` | `1.80e-09` |
| chainsing-50000-2 | Primal | 3/3 | 0.069 | 1.222 | 0.42 | `1513.4129932380` | `4.67e-14` | `4.67e-14` | `5.24e-13` | `5.33e-13` |
| chainsing-50000-2 | Clarabel | 3/3 | 4.259 | 5.083 | 0.81 | `1513.4129214924` | `1.21e-09` | `1.66e-13` | `8.38e-09` | `1.13e-09` |
| chainsing-50000-3 | Primal | 3/3 | 0.052 | 0.811 | 0.32 | `1513.4129932394` | `0.00e+00` | `1.18e-19` | `2.32e-12` | `2.34e-12` |
| chainsing-50000-3 | Clarabel | 0/3 | 2.621 | 3.240 | 0.61 | `1513.4128558125` | `4.91e-09` | `1.03e-13` | `7.21e-08` | `4.72e-09` |

Su `-1` entrambi i solver verificano tutte le prove e la differenza
relativa degli obiettivi è `5.44e-10`. Il rapporto dei tempi
Clarabel/Primal è 18,7 per il solve e 1,62 in parete. L'errore
relativo tra l'obiettivo ricalcolato e quello riportato da Primal
è `1.17e-12`.
Su `-2` entrambi passano i controlli indipendenti, con distanza
relativa `4.74e-08` fra gli obiettivi pubblicati.
Su `-3` Clarabel restituisce `AlmostSolved` e il verificatore
respinge tutti e tre i punti per complementarità. Il tempo di solve
di Primal copre `PRIMAL_optimize`; quello di Clarabel esclude la
costruzione del solver. La parete include lettura, setup, solve e
verifica.
[Protocollo](docs/mittelmann.md#wide-cone-augmented-kkt) ·
[Derivazione](algorithms/socp_symmetric_kkt.md#fixed-axis-rotated-epigraphs)

### Verifica corrente dei casi chainsing

Il **2026-12-26** il runner ha ripetuto i tre casi con un processo per
solver e istanza, un thread, verifica a `1e-8`, 60 s e 8 GiB. La build
Primal include la verifica dopo il ripristino degli alias e la correzione
del limite di iterazioni per la barriera a coppie. La tabella del
[README](README.md#mittelmann-large-socp) riporta tempi e memoria.

| Istanza | Errore massimo Primal | Errore massimo Clarabel 0.11.1 |
|---|---:|---:|
| `chainsing-50000-1` | `1.17e-12` | `3.85e-9` |
| `chainsing-50000-2` | `5.33e-13` | `8.38e-9` |
| `chainsing-50000-3` | `2.34e-12` | `7.21e-8` |

Clarabel ha terminato `-2` e `-3` con `AlmostSolved`. Il punto di `-2`
supera la verifica sul CBF originale. Su `-3` la complementarità supera
la tolleranza richiesta.

### Verifica delle istanze db entro 60 s

Misurata il **2026-12-26** su Apple M5 Max con Apple clang 21 a `-O2`
e Clarabel 0.11.1. Una prova per solver e istanza sul CBF originale,
un thread, 60 s nel solver e di parete, 8 GiB per processo. Il runner
usa `--wide-kkt` per Primal e verifica gli errori scalati a `1e-8`.
La riga Primal di `db-joint-soerensen` è stata rimisurata il
**2026-12-27** sulla revisione `e9a3ef3`, che include la LDL a supernodi.
La prova di
`db-plate-yield-line` include anche la correzione del limite di iterazioni.

| Istanza | Solver | Esito | Solve (s) | Parete (s) | Picco RSS (GiB) | Errore massimo di verifica |
|---|---|---|---:|---:|---:|---:|
| db-joint-soerensen | Primal | Timeout in solve | — | 60.071 | 4.68 | — |
| db-joint-soerensen | Clarabel | NumericalError | 41.994 | 45.052 | 3.58 | — |
| db-plate-yield-line | Primal | Ottimo verificato | 48.524 | 49.503 | 0.91 | `4.97e-9` |
| db-plate-yield-line | Clarabel | Solved, complementarità fuori soglia | 7.024 | 7.860 | 0.90 | `1.39e-3` |

Sul CBF di `db-plate-yield-line`, Primal ha obiettivo `−0.2558827132915837`,
residuo primale `5.42e-13`, residuo duale `2.65e-9`, gap relativo `2.47e-9`
e complementarità `4.97e-9`.

Per riprodurre le prove, usare `--cases db-joint-soerensen db-plate-yield-line`
e `--runs 1` nel comando del [protocollo di verifica](docs/mittelmann.md#wide-cone-augmented-kkt).

#### Profilo sperimentale del KKT sparso

Su `db-joint-soerensen`, dopo aver sostituito le variabili definite da
equazioni affini, il KKT aumentato ha 3.289.139 righe e 9.157.708
coefficienti nel triangolo superiore. Nello stesso prototipo, contare
i vicini distinti nel grafo quoziente ha ridotto i coefficienti di `L`
da 98.741.607 a 18.863.005 e il tempo CPU della prima fattorizzazione da
42,855 s a 0,407 s. Il solve avanzava quindi oltre la prima iterazione.
Con la metrica dei coni di dimensione tre in coordinate spettrali,
all'iterazione 83 il gap interno era `2.15e-3` e la complementarità
`7.95e-2`. La prova ha raggiunto il limite di 60 s con 3,70 GiB di RSS.

Su `db-plate-yield-line`, le sostituzioni lasciano uguaglianze omogenee
e un punto iniziale strettamente ammissibile. Una barriera primale ha
raggiunto un gap interno di `8.47e-5` prima del limite di 60 s. I dati
di questo profilo provengono da prototipi separati. In queste prove
nessuna delle due istanze ha raggiunto un ottimo verificato a `1e-8`.

Il **2026-12-21** la rifinitura semiliscia ha usato
l'equazione `z = Π_K(z − s)` sul punto omogeneo rinormalizzato. Su
`db-joint-soerensen` la proiezione esatta ha prodotto un primo sistema
di Newton con residuo `9.22e-6` dopo il raffinamento. La proiezione
liscia, con lo stesso ordinamento LDL, ha ridotto la norma delle
equazioni da `2.03e-2` a `5.92e-4` e la complementarità interna da
`0.794` a `0.0594`. Il gap interno è aumentato fino a `0.447`.

Su `db-plate-yield-line` la stessa rifinitura ha raggiunto
complementarità interna `1.16e-5` e gap `5.99e-4` in 42,673 s
di solve con 0,89 GiB di RSS. I due coni ruotati di ogni coppia
hanno teste di somma costante. Tutte le 36.723 coordinate di traccia
intervengono nelle uguaglianze del modello. Fissarle al centro delle
coppie restringerebbe l'insieme ammissibile.
Calcolare direttamente la variazione della barriera ha confermato
che i passi finali erano già pieni. Dopo 60 s il parametro di barriera
era ancora `1.36e-10`, lo stesso livello del prototipo precedente.
Con una regolarizzazione proporzionale al parametro di barriera,
318 fattorizzazioni hanno richiesto un nuovo tentativo a `1e-7`.
La prova si è fermata allo stesso livello di barriera entro 60 s.

#### Pivot a blocchi e regolarizzazione

Su `db-joint-soerensen`, ridurre lo shift uniforme da `1e-7` a
`1e-12` ha fatto emergere una cancellazione nel fattore LDL. Il
primo pivot rifiutato valeva `−1.22e-4` a fronte di contributi di
modulo complessivo `2e12`. Il prototipo successivo accoppia le
colonne primali con le righe delle uguaglianze o dei coni, ordina
il grafo contratto e fattorizza le coppie come pivot `2×2`. Il
matching con cammini aumentanti ha accoppiato tutte le 1.248.749
colonne primali del modello ridotto. A `1e-12` i primi otto fattori
sono stati accettati. Un pivot `2×2` ha poi perso l'inerzia attesa.
Un pavimento applicato solo ai pivot duali scalari ha modificato
165 pivot per fattore nelle prime nove iterazioni. I moltiplicatori
più grandi di `L` sono rimasti vicini a `1e12`, anche usando
coordinate di cono fisse.

Su `db-plate-yield-line` il fattore a blocchi ha lavorato fino a
uno shift di `1.36e-10`, con un pavimento applicato localmente.
Dopo 60 s il gap interno era ancora `0.272`. Eliminare le variabili
di cono dal sistema Newton ha ridotto la dimensione del KKT da
392.110 a 171.772. Il gap interno minimo è sceso da `8.47e-5`
a `1.35e-5`, con un picco RSS di 0,79 GiB. La rifinitura proiettata
avviata da un punto centrato della barriera ha raggiunto un gap
interno di `4.18e-6` e una complementarità di `5.20e-8`.
Una transizione più rapida tra i livelli di barriera ha portato
queste misure a `4.15e-6` e `7.69e-9` entro 60 s, con un picco RSS
di 0,99 GiB. L'ottimo resta da verificare sul CBF originale.

#### Ricostruzione duale per coppie su db-plate-yield-line

Il predittore tangente per la transizione di barriera ha anticipato
la rifinitura. Al limite di 60 s, la rifinitura riportava un gap
interno di `3.25e-6` e una complementarità di `5.04e-9`, con
0,99 GiB di RSS. Il termine di stazionarietà pesato dal punto
primale contribuiva per `−3.26e-6` al gap firmato. La violazione
primale di cono nel modello ridotto era `1.92e-7` prima della
normalizzazione.

Per ogni coppia di coni, la ricostruzione duale usa la funzione di
supporto della regione locale `|t| + hypot(u,v) <= R`. Dopo aver
normalizzato il moltiplicatore della colonna di carico, questa
ricostruzione ha ridotto il residuo di stazionarietà a `1.6e-15`.
Il gap con i moltiplicatori ricostruiti era `1.37e-5`.

Mantenendo il punto all'interno dei coni e passando dal KKT
condensato a quello aumentato negli ultimi stadi, il gap
diretto è sceso a `4.35e-10`, con residui interni primale
`1.16e-13` e duale `4.51e-10`. A quel punto il parametro di
barriera `5.62e-13` teneva ancora la complementarità aggregata
intorno a `3.3e-8`. Il miglior gap dopo la ricostruzione duale
era `2.14e-6`. Il prototipo ha raggiunto il limite di 60 s con
0,97 GiB di RSS prima di ottenere un ottimo verificato sul CBF originale.

#### Barriera a coppie nel solver: db-plate-yield-line verificata

Il percorso a coppie di coni di Lorentz è ora nel solver, attivo solo con
`--wide-kkt` (`GMB_SOCP_LDL_WIDE`). La sostituzione degli alias lavora sul
modello ridotto (110.170 colonne, 61.602 uguaglianze, 220.338 righe di cono)
e vi prova solo `socp_solve_paired_csr`; se la struttura manca, si torna al
modello originale e all'instradamento di prima, con la riduzione degli
epigrafi per chainsing. L'ordinamento è `spqd_analyze_amd` (grado esterno
`|Le \ Lp|` esatto, assorbimento, righe dense in coda), senza dipendenze
esterne. Dopo il passo tangente i primi due passi di ricentratura riusano la
fattorizzazione precedente (correttore a corda) e ne chiedono una nuova solo
se la ricerca di linea fallisce. Il tetto locale è `4 × max_iter`, saturato
a `INT_MAX`, con il budget globale condiviso fra i percorsi.

Dopo il ripristino delle variabili e dei moltiplicatori eliminati, Primal
ricontrolla ammissibilità, stazionarietà, complementarità e gap sulle
righe coniche assemblate prima della sostituzione. Se il punto supera
anche questo controllo, il runner lo verifica indipendentemente sulle
righe del CBF. Se il controllo interno fallisce, il percorso sparso
ordinario usa il budget residuo.

Misurato il **2026-12-24** con il runner ufficiale, un thread, `1e-8`,
limite 60 s, export pulito di `e36c9d8` con questi file:

| Istanza | Solve (s) | Parete (s) | RSS (GiB) | Esito |
|---|---:|---:|---:|---|
| `db-plate-yield-line` | 48,654 | 49,653 | 0,91 | verificata |
| `chainsing-50000-1` | 0,110 | — | 0,55 | verificata |
| `chainsing-50000-2` | 0,088 | — | 0,45 | verificata |
| `chainsing-50000-3` | 0,062 | — | 0,36 | verificata |
| `db-joint-soerensen` | — | 60 | 2,49 | limite di tempo, come prima |

Su db-plate: obiettivo `-0,25588271329`, residuo primale `5.4e-13`, duale
`2.6e-9`, complementarità `5.0e-9`, gap `2.5e-9`. Il margine sul limite è
di circa 11 s. Senza il correttore a corda, la stessa base a 40 s era a
`mu=4.7e-11`, con il correttore a `1.3e-11`.

Limite noto: a tolleranza `1e-8` su modelli minuscoli con questa struttura
(test T370, 12 coni) il percorso si ferma a `mu≈8e-11`; a `1e-7` converge in
42 iterazioni. Il metodo è sensibile al rumore numerico: il dylib del
prototipo del 23 dicembre (213 iterazioni) non è riproducibile dai
sorgenti e lo stesso algoritmo ha dato tra 135 e oltre 400 iterazioni a
seconda dell'ordinamento. Una singola esecuzione verificata non esclude
variazioni.

#### LDL a supernodi e db-joint-soerensen

`spqd_analyze_super` fattorizza la stessa matrice quasi definita della LDL
scalare (stessa equilibratura, stesso spostamento `segno × reg` sulla
diagonale scalata, stesso rifiuto di un pivot di segno sbagliato), ma su
pannelli densi: ordinamento a grado minimo, postordine dell'albero di
eliminazione, supernodi fondamentali con amalgamazione rilassata, aggiornamenti
come prodotti a tile 4×4 e sostituzione per pannelli. Il test T371 confronta
le due soluzioni su una KKT a griglia.

Misurato il **2026-12-24** con un harness a parte (non incluso nel repo) su
matrici KKT a griglia, un thread, `-O2`:

| Matrice | n | LDL scalare | LDL a supernodi | Differenza delle soluzioni |
|---|---:|---:|---:|---:|
| griglia 2D 400×400 | 320.000 | 4,24 s | **0,09 s** | `6e-15` |
| griglia 3D 30³ | 54.000 | 7,74 s | **0,38 s** | `6e-14` |
| griglia 3D 45³ | 182.250 | 262,7 s | **5,94 s** | `1e-13` |

Il percorso è attivo per la KKT simmetrica dei modelli grandi con soli coni
piccoli sotto `--wide-kkt` (`allow_qd=2`): analisi con ordinamento "large"
(prima `sym_amd`, che su db-joint non finiva una iterazione in oltre 100 s),
regolarizzazione `1e-8`, `forcing` `2e-8` e punto iniziale con margine pari a
0,1 volte la scala dei dati. Su `db-joint-soerensen` (n=4,43 milioni, 26,3
milioni di coefficienti non nulli in L) la prova diagnostica del 24 dicembre
ha misurato iterazioni di 0,65–1,4 s e un calo del gap da `3.9e5` a `0.8`
in 50 s. Il residuo duale si è fermato a `3e-7` e il secondo tentativo
si è concluso con errore. La tabella sopra riporta l'esito del runner.

#### Diagnostica delle direzioni di Newton su db-joint-soerensen

Una prova diagnostica del **2026-12-26** ha saltato GMRES per le direzioni
supernodali che già soddisfacevano la soglia `2e-8` sul sistema di Newton.
Entro 60 s la base ha eseguito 40 chiamate a GMRES e raggiunto un gap
interno di `0.297`. La variante ne ha eseguite 16 e ha raggiunto `0.115`.
Il residuo duale interno della variante era `9.05e-7`, rispetto a
`5.79e-7` nella base. Entrambe le prove sono scadute prima di produrre
un punto da verificare sul CBF. La variante è rimasta sperimentale.

Le prove successive usano lo stesso CBF e lo stesso limite di 60 s e
8 GiB. Il gap e il residuo duale sono quelli dell'ultimo iterato
registrato dal solver. Tutte le righe seguenti sono diagnostiche e
terminano al limite di tempo.

| Variante | Iterati | Gap interno | Residuo duale interno | Picco RSS (GiB) |
|---|---:|---:|---:|---:|
| Accettazione del residuo Newton a `2e-8` | 54 | `0.115` | `9.05e-7` | 4.62 |
| Test separato sulla stazionarietà in Newton | 36 | `7.88` | `7.27e-10` | 4.63 |
| LDL dopo sostituzione degli alias | 53 | `0.0161` | `8.95e-8` | 4.33 |
| LDL ridotta e correttore per incremento | 57 | `0.00619` | `5.65e-8` | 4.37 |
| Raffinamento tardivo del solo correttore | 53 | `0.0154` | `1.63e-8` | 4.37 |

La sostituzione elimina 499.776 variabili e altrettante uguaglianze,
oltre a 145.680 vincoli di segno implicati dai coni. Il KKT scende
da 4.434.371 a 3.289.139 righe. Il correttore parte dalla direzione
affine verificata e usa la stessa fattorizzazione per risolvere la
differenza dei termini noti. La direzione risultante è controllata
sul KKT senza regolarizzazione.

Il raffinamento del solo correttore applica il test di
stazionarietà dopo che il gap interno scende sotto `0.2` e
il residuo primale sotto `1e-8`. La maggiore accuratezza
ha ridotto il numero di iterati ottenuti entro 60 s. Il miglior
gap resta quello del correttore per incremento.

Una terza passata sulle uguaglianze con al massimo sei coefficienti
ha ridotto il KKT a 2.291.907 righe. Il lavoro stimato della
fattorizzazione è rimasto vicino a `3.8e9` operazioni per iterazione.
La prova del **2026-12-27** si è fermata con gap `0.0249` e residuo
duale `2.35e-7` in 4,09 GiB.

#### Diagonalizzazione dei blocchi Lorentz su db-joint-soerensen

Le prove del **2026-12-27** e **2026-12-28** partono dal
KKT ridotto e dal correttore per incremento. Ogni prova usa
un thread, 60 s di parete e il limite RSS di 8 GiB. I gap
e i residui riportati vengono dall'ultimo iterato registrato.

| Variante sperimentale | Iterati | Gap interno | Residuo duale interno | Picco RSS (GiB) |
|---|---:|---:|---:|---:|
| Eliminazione dei moltiplicatori ortante a supporto singolo | 56 | `0.00728` | `5.88e-8` | 4.53 |
| Passi distinti dopo la fattibilità primale | 58 | `0.00512` | `3.99e-8` | 4.33 |
| Metrica NT spettrale dei SOC tridimensionali | 84 | `0.00170` | `6.40e-6` | 4.39 |
| Metrica e correttore SOC tridimensionali in coordinate spettrali | 81 | `0.00146` | `6.91e-6` | 4.39 |

La condensazione dell'ortante elimina 250.617 incognite dal
fattore e lascia circa `3.77e9` operazioni stimate per
fattorizzazione. La metrica spettrale riduce le invocazioni di
GMRES da 29 a 11, con residuo duale più alto. Nel tentativo di
riusare la LDL, tutti i 31 predittori hanno richiesto una nuova
fattorizzazione. La proiezione semiliscia ha accettato passi fino
a `0.0078125` e il suo gap è sceso da `0.1175` a `0.07091`
in 16 iterati registrati. Le prove restano diagnostiche.

La sonda spettrale ha salvato l'iterato 77 prima del limite di
60 s, con un picco di 4,41 GiB. Dopo il timeout, il verificatore
indipendente ha letto il punto salvato e il CBF originale.
Il residuo primale era `3.70e-11`, il residuo duale `7.31e-7`,
il gap relativo `0.00405` e la complementarità `0.00533`.
Il punto non ha superato la verifica di ottimalità a `1e-8`.

## Pilota QP Mittelmann

Eseguito il **2026-12-06** su Apple M5 Max, 128 GiB, macOS 27.2.1, con
Primal 0.1.8 (sorgenti `bbfd5fc`, Apple clang 21, `-O2`) e HiGHS 1.15.1.
Tre processi per istanza e per solver, con ordine alternato e un thread.
Il limite esterno è di 12 s per processo. I due solver leggono i QPS
originali archiviati dagli autori. Il verificatore confronta i modelli
caricati e controlla i residui KKT sul modello originale a `1e-8`.
La [guida al runner](docs/mittelmann.md) documenta formule, file e ripresa.
La [tabella Mittelmann](https://plato.asu.edu/ftp/qpbench.html) usa un altro
host e un limite di un'ora. Il pilota riporta il confronto locale.

Le mediane misurano la sola chiamata di solve. Il grassetto evidenzia il
più rapido quando tutti e tre i risultati di entrambi i solver rispettano
il criterio. I limiti di processo comprendono anche il caricamento.

| Istanza | Primal solve (ms) | Primal verificati | HiGHS solve (ms) | HiGHS verificati |
|---|---:|---:|---:|---:|
| `HS21` | 0.0248 | 3/3 | 0.3302 | 0/3 |
| `HS35` | 0.0506 | 3/3 | 0.3165 | 0/3 |
| `QAFIRO` | 0.1435 | 3/3 | 0.6002 | 0/3 |
| `PRIMAL1` | **0.4283** | 3/3 | 16.6117 | 3/3 |
| `CVXQP1_S` | **0.5462** | 3/3 | 1.2273 | 3/3 |
| `CVXQP1_M` | Limite 12 s | 0/3 | 47.7549 | 3/3 |
| `CVXQP1_L` | Limite 12 s | 0/3 | Limite 12 s | 0/3 |

Primal supera il criterio in **5 istanze su 7** (15/21 solve). HiGHS lo
supera in **3 su 7** (9/21 solve). Su `HS21`, `HS35` e `QAFIRO` HiGHS
restituisce `Optimal` con un massimo errore KKT rispettivamente di
`3.85e-7`, `2.61e-8` e `4.70e-5`. `HS21` include la costante `-100`
del QPS e ha obiettivo verificato `-99.96`. `PRIMAL1` ha obiettivo
verificato `-0.035012965733477`. Per entrambi, il limite interno
cambia il percorso di Primal. Il pilota usa il limite esterno.

Su `CVXQP1_M` HiGHS passa in 47.75 ms e Primal raggiunge il limite
in tutte le prove. Su `CVXQP1_L` entrambi raggiungono il limite.
Il picco del processo Primal su `CVXQP1_L` è **14.6 GiB** con questo
budget, compresi runner e verificatore. I test sintetici confermano
ottimo, certificato d'inammissibilità, file invalido e timeout.
La ripresa ha riutilizzato i 42 record senza avviare altre solve.

### Verifica del KKT sparso

Ripetuto il **2026-12-06** sullo stesso host con il KKT sparso esteso
(Apple clang 21, `-O2`) e HiGHS 1.15.1.
Stessi file, tolleranza `1e-8`, un thread, limite esterno di 12 s e
tre prove alternate. Tempi di solo solve.

| Istanza | Primal solve (ms) | Primal verificati | HiGHS solve (ms) | HiGHS verificati |
|---|---:|---:|---:|---:|
| `HS21` | 0.0240 | 3/3 | 0.2356 | 0/3 |
| `HS35` | 0.0388 | 3/3 | 0.2418 | 0/3 |
| `QAFIRO` | 0.1208 | 3/3 | 0.4705 | 0/3 |
| `PRIMAL1` | **0.3127** | 3/3 | 12.4386 | 3/3 |
| `CVXQP1_S` | **0.4504** | 3/3 | 0.8820 | 3/3 |
| `CVXQP1_M` | **27.6315** | 3/3 | 38.7418 | 3/3 |
| `CVXQP1_L` | Limite 12 s | 0/3 | Limite 12 s | 0/3 |

Primal verifica **6 istanze su 7** (18/21 solve), HiGHS **3 su 7**
(9/21 solve). Su `CVXQP1_M` il massimo errore KKT originale di Primal
è `2.54e-9` e l'obiettivo è `1087511.570077`. Nessuno dei due solver
pubblica un ottimo verificato su `CVXQP1_L` entro il limite.
Il picco RSS di Primal su `CVXQP1_L` scende da 14,6 a **1,87 GiB**
a parità di budget. Il percorso evita la matrice di Schur densa finché
il fattore sparso fornisce direzioni valide.

### QP di grandi dimensioni

QPS originali, Apple M5 Max, Apple clang 21 `-O2`,
HiGHS 1.15.1, un thread, limite per processo di 60 s e 8 GiB di RSS.
Il verificatore ricostruisce i KKT a `1e-8` sul modello originale.
Lettura e solve misurano le rispettive chiamate del solver. Il wall include
anche avvio del processo, confronto dei modelli e verifica della soluzione.
Le righe con 3/3 riportano le mediane di tre prove e il picco RSS
massimo. Le altre righe sono prove singole.

| Data | Istanza | Variabili × vincoli | Solver | Lettura (s) | Solve (s) | Wall (s) | RSS (MiB) | Esito |
|---|---|---:|---|---:|---:|---:|---:|---|
| 2026-12-06 | `CONT-201` | 40.397 × 40.198 | Primal `a8e5091` | 35,123 | 14,360 | 49,878 | 335,3 | Ottimo verificato |
| 2026-12-06 | `CONT-201` | 40.397 × 40.198 | HiGHS | — | — | 60,013 | 797,4 | Limite durante il solve |
| 2026-12-10 | `CONT-201` | 40.397 × 40.198 | Primal `ab04d90` | 0,070 | 14,759 | 15,845 | 337,0 | Ottimo verificato |
| 2026-12-10 | `CONT-201` | 40.397 × 40.198 | HiGHS | — | — | 60,010 | 797,3 | Limite durante il solve |
| 2026-12-10 | `BOYD2` | 93.263 × 186.531 | Primal `ab04d90` | — | — | 60,007 | 342,7 | Modelli allineati, limite durante il solve |
| 2026-12-10 | `BOYD2` | 93.263 × 186.531 | HiGHS | — | — | 60,009 | 519,6 | Limite durante il solve |
| 2026-12-10 | `CONT-201` | 40.397 × 40.198 | Primal con coda di priorità | 0,065 | 12,728 | 13,125 | 332,7 | Ottimo verificato |
| 2026-12-10 | `BOYD2` | 93.263 × 186.531 | Primal con coda di priorità | 0,157 | 24,794 | 25,709 | 423,9 | Ottimo verificato 3/3 |
| 2026-12-10 | `CVXQP1_L` | 10.000 × 5.000 | Primal `eb0425a` | — | — | 60,029 | 1.908,4 | Limite durante il solve |
| 2026-12-10 | `CVXQP1_L` | 10.000 × 5.000 | Primal con shift duale scalato | 0,019 | 20,626 | 20,905 | 1.910,3 | Ottimo verificato 3/3 |
| 2026-12-10 | `CVXQP1_L` | 10.000 × 5.000 | HiGHS | — | — | 60,004 | 124,5 | Limite durante il solve |
| 2026-12-13 | `CONT-300` | 90.597 × 90.298 | Primal | 0,195 | 58,313 | 59,302 | 718,1 | Ottimo verificato 3/3 |
| 2026-12-13 | `EXDATA` | 3.000 × 3.001 | Primal | 0,182 | 0,836 | 1,796 | 357,2 | Ottimo verificato 3/3 |

Su `CONT-201` le tre build Primal restituiscono l'obiettivo
`0.192483371011835`, gli stessi vettori primali e duali e un massimo
errore KKT di `1.68e-9`.
Il lettore indicizza i nomi di righe e colonne e riusa i nomi già
validati per popolare il task. La coda di priorità mantiene l'ordine
per grado e indice evitando le scansioni del grafo a ogni pivot.
Su `BOYD2` il sistema sparso ha 466.316 vertici. Nelle tre prove Primal
verifica l'obiettivo `21.25676700386612` con massimo errore KKT
`3.26e-11`, in 25,48–26,61 s di processo.
[Comando riproducibile](docs/mittelmann.md#large-qp-pilot)

Su `CVXQP1_L` lo shift duale del KKT varia con la scala dei coefficienti
dell'obiettivo. La build precedente scendeva a `4.12e-13` di
complementarità relativa, ma aveva ancora un residuo primale interno
di `2.03e-5` alla trentesima iterazione. La build aggiornata verifica
`108704799.95314738` in tutte e tre le prove. Sul QPS originale il
residuo primale è `1.08e-10`, il residuo duale misurato è zero e il
gap relativo è `3.54e-10`. I tempi complessivi sono 19,55–24,07 s.
[Shift del KKT](algorithms/quadratic_programming.md#the-newton-system)

Nello stesso giro, tre prove alternate per solver su `CVXQP1_M`
rispettano tutte il criterio a `1e-8`. Le mediane del solo solve
sono **26,893 ms** per Primal e 36,476 ms per HiGHS. Il massimo errore
KKT di Primal è `5.25e-10`.

La build aggiornata conferma un ottimo verificato anche nei due
controlli singoli su `CONT-201` (12,57 s complessivi, massimo KKT
`1.68e-9`) e `BOYD2` (24,83 s, massimo KKT `4.57e-11`).

Su `CONT-300`, il secondo tentativo di fattorizzazione sparsa usa una
perturbazione diagonale nelle coordinate equilibrate. Il postsolve azzera
prezzi di bound inattivi entro la tolleranza duale quando questo ripristina
il gap richiesto. Il massimo errore KKT è `2.33e-9`. Su `EXDATA`,
l'eliminazione delle variabili epigrafiche riduce il QP a 1.500 coordinate
con penalità in valore assoluto. Il massimo errore KKT è `2.03e-13`.
HiGHS raggiunge 60 s su `CONT-300` e ottiene un errore KKT di `2.41e-5`
su `EXDATA` nella campagna del corpus.
[Derivazione del percorso epigrafico](algorithms/quadratic_programming.md#quadratic-objectives-with-absolute-value-penalties)

## Campagna Mittelmann sui 138 QP

Campagna del **2026-12-11** sui 138 QPS originali Maros–Mészáros,
Apple M5 Max, Apple clang 21 `-O2` e HiGHS 1.15.1. Ogni processo usa
un thread e un budget RSS di 8 GiB. La prima passata usa 5 s e ogni
timeout viene riprovato con 60 s. Le riprove di copertura usano fino a
quattro worker HiGHS e tre Primal, ciascuno isolato. I tempi riportati
provengono invece dalle tre prove per solver eseguite in serie, in
ordine alternato, sulle coppie con ottimi e obiettivi concordi.
Il verificatore ricontrolla i KKT sul modello originale a `1e-8`.
Un tempo in grassetto indica lo stesso vincitore in tutte e tre le prove.
Un tempo preceduto da ≈ viene da una sola prova di copertura.
[Protocollo riproducibile](docs/mittelmann.md#full-qp-corpus)

| Esito | Primal | HiGHS |
|---|---:|---:|
| Ottimo verificato | 138 | 30 |
| KKT fuori tolleranza | 0 | 73 |
| Limite iterazioni | 0 | 0 |
| Limite 60 s | 0 | 14 |
| Lettura | 0 | 3 |
| Modello diverso | 0 | 1 |
| Limite RSS | 0 | 0 |
| Errore solver | 0 | 17 |

Entrambi i solver completano tre misure verificate per **28** istanze.
Primal è più rapido in tutti e tre i giri su **24** di queste.
Un ottimo nativo respinto dal verificatore appare come «KKT fuori tolleranza».
«Lettura» comprende i modelli che il lettore di riferimento ha respinto.
«Modello diverso» segnala una differenza nei dati caricati dai due lettori.
La verifica del **2026-12-13** su `DPKLO1` usa il lettore HiGHS in
formato fisso, con accordo esatto dei modelli caricati.

Rispetto alla prima passata, Primal recupera gli ottimi di `DPKLO1`, `QBORE3D`, `QBRANDY`, `QPCBOEI1`, `QSTANDAT`, `VALUES`.

Nel follow-up del **2026-12-13** Primal recupera 11 ottimi, ciascuno
confermato in tre prove. Le quattro nuove vittorie su tempi di solve
sono `CVXQP2_S`, `QSHIP04L`, `QSHIP08S` e `QSHIP12S`. HiGHS ha la
mediana più bassa su `QSHIP04S` e vince due prove su tre. Gli altri sei ottimi verificati sono `CONT-300`,
`EXDATA`, `LISWET4`, `QETAMACR`, `QSHELL` e `UBH1`. I test di
copertura di quel giro lasciavano 49 istanze aperte.

Nel giro successivo del **2026-12-13**, lo screening dei 49 casi parte
dai limiti di iterazione. Primal recupera **17 ottimi a `1e-8`**, ciascuno
confermato in tre prove sul QPS originale. La regressione convessa risolve
tutti i 12 `LISWET`, con mediane del solo solve tra 16,78 e 54,20 ms. Il
massimo errore KKT della famiglia è `4.16e-10`. Si aggiungono
`POWELL20`, `QFFFFF80`, `QGROW15`, `QGROW22`, `QISRAEL`, `QPCBOEI2`,
`QSC205` e `QSCSD8`. `QSCFXM2` restituisce un punto candidato con
errore primale `3.03e-4`. Quel giro lasciava 32 istanze aperte.

Il **2026-12-15** Primal verifica altri **12 ottimi a `1e-8`** in tre
prove sul QPS originale. Tra i limiti di iterazione recupera `QGROW7`,
`QPCSTAIR`, `QSCRS8`, `QSIERRA`, `STADAT2` e `YAO`. Il
controllo della fattibilità nelle unità originali recupera `PRIMALC2`,
`QADLITTL`, `QBANDM`, `QSCTAP1` e `QSHARE1B`. `QGFRDXPN` e
`QSCFXM2` si arrestano senza un ottimo verificato. `YAO` richiede
6,13 ms di mediana. Il nuovo lettore fisso recupera `QFORPLAN`
in 80,68 ms di mediana dopo il confronto esatto di coefficienti e bound.
HiGHS in formato fisso restituisce un candidato con errore KKT `6.47e-7`
su `QFORPLAN`. Le altre misure HiGHS provengono dalla campagna di riferimento.
Quel giro lasciava 20 istanze senza ottimo Primal verificato.
[Protocollo di verifica](docs/mittelmann.md#what-the-verifier-checks)
[Regressione convessa e ripartenza IPM](algorithms/quadratic_programming.md#convex-regression-with-second-difference-constraints)

Nel giro successivo del **2026-12-15**, Primal verifica altri **sei
ottimi a `1e-8`** in tre prove seriali, con limite di 60 s e 8 GiB.
Il nuovo percorso diagonale risolve `HUES-MOD`, `HUESTIS` e `KSIP`.
La ripartenza dal centro dell'ortante recupera `QBEACONF`, `QSTAIR`
e `LASER`. Per `HUES-MOD`, `HUESTIS`, `KSIP` e `LASER`, il
verificatore ricostruisce le matrici dalle colonne dei QPS e controlla
i coefficienti che HiGHS scarta. Confronta anche il modello risultante
con quello caricato da Primal prima del solve. I tempi di questi
quattro QP misurano la copertura sul QPS originale. Restano invariate
le 24 vittorie nelle 28 coppie confrontabili. Primal legge tutte le
138 istanze. Quel giro ne lasciava 14 senza ottimo verificato.
[Protocollo sui coefficienti dei QPS](docs/mittelmann.md#what-the-verifier-checks) ·
[Derivazione dei percorsi diagonali](algorithms/quadratic_programming.md#diagonal-qps-with-few-active-constraints)

Nel giro seguente del **2026-12-15**, il punto interno sparso
ricontrolla il candidato dopo il postsolve prima di arrestarsi.
Primal verifica cinque altri ottimi in tre prove seriali a `1e-8`,
60 s e 8 GiB. Sono `QSCAGR7`, `QSCFXM1`, `QSCSD6`, `QSHARE2B`
e `STCQP2`. Il maggiore errore KKT delle 15 prove è `1.04e-9`.
`QE226` raggiungeva ancora il limite di iterazioni dopo il rifiuto del
candidato fuori tolleranza. Quel giro lasciava nove casi aperti.

Due ulteriori recuperi del **2026-12-15** portano la copertura a **131/138**.
`QE226` usa il recupero dei prezzi dei bound in ordine inverso delle
deduzioni. `QSCFXM2` converge con una ripartenza che rafforza la
regolarizzazione delle uguaglianze. Entrambi passano tre prove
seriali a `1e-8`, 60 s e 8 GiB. Quel giro lasciava sette casi
al limite di iterazioni.
[Recupero dei prezzi](algorithms/presolve.md#redundant-rows-and-bound-tightening)

Un'ulteriore verifica del **2026-12-15** porta la copertura a **134/138**.
Dopo uno stallo del QP sparso, Primal può ricostruire la forma
standard senza equilibratura di righe e colonne. `QRECIPE`,
`QSCFXM3` e `QPILOTNO` passano tre prove a `1e-8` con lo
stesso budget complessivo di iterazioni, 60 s e 8 GiB.
In quel giro restavano al limite di iterazioni `QCAPRI`, `QGFRDXPN`, `STADAT1`
e `STADAT3`.

Il **2026-12-15** il percorso predefinito completa la copertura a
**138/138**. `QCAPRI` converge tramite il ripiego conico automatico
che usa le iterazioni residue del QP. `QGFRDXPN` rientra nella
tolleranza dopo la proiezione sulle uguaglianze originali.
`STADAT1` e `STADAT3` mantengono una sola colonna per ogni
variabile libera. Lo stesso percorso riduce la mediana di
`STADAT2` da 1.618,21 a 37,47 ms.
Tutti e cinque i casi passano tre prove seriali a `1e-8`, 60 s
e 8 GiB, con verifica KKT indipendente sui file originali.
[Algoritmi QP](algorithms/quadratic_programming.md)

### Esiti delle 138 istanze

| Istanza | Primal | HiGHS | KKT max Primal | KKT max HiGHS | Primal solve (ms) | HiGHS solve (ms) |
|---|---|---|---:|---:|---:|---:|
| `AUG2D` | Ottimo verificato | Errore solver | `1.03e-12` | — | ≈138.27 | — |
| `AUG2DC` | Ottimo verificato | Errore solver | `3.24e-13` | — | ≈134.56 | — |
| `AUG2DCQP` | Ottimo verificato | Limite 60 s | `5.68e-14` | — | ≈311.66 | — |
| `AUG2DQP` | Ottimo verificato | Limite 60 s | `1.51e-09` | — | ≈270.59 | — |
| `AUG3D` | Ottimo verificato | KKT fuori tolleranza | `2.83e-11` | `6.55e-07` | ≈1335.7 | — |
| `AUG3DC` | Ottimo verificato | KKT fuori tolleranza | `3.07e-12` | `3.95e-07` | ≈1355.6 | — |
| `AUG3DCQP` | Ottimo verificato | KKT fuori tolleranza | `2.02e-12` | `6.80e-07` | ≈12.651 | — |
| `AUG3DQP` | Ottimo verificato | KKT fuori tolleranza | `4.24e-09` | `9.12e-07` | ≈12.035 | — |
| `BOYD1` | Ottimo verificato | Limite 60 s | `1.44e-09` | — | ≈503.19 | — |
| `BOYD2` | Ottimo verificato | Limite 60 s | `4.57e-11` | — | ≈27641 | — |
| `CONT-050` | Ottimo verificato | KKT fuori tolleranza | `7.81e-12` | `3.65e-04` | ≈41.495 | — |
| `CONT-100` | Ottimo verificato | KKT fuori tolleranza | `6.56e-14` | `1.42e-03` | ≈456.21 | — |
| `CONT-101` | Ottimo verificato | Limite 60 s | `3.70e-11` | — | ≈456.09 | — |
| `CONT-200` | Ottimo verificato | Limite 60 s | `9.97e-14` | — | ≈16217 | — |
| `CONT-201` | Ottimo verificato | Limite 60 s | `1.68e-09` | — | ≈16435 | — |
| `CONT-300` | Ottimo verificato | Limite 60 s | `2.33e-09` | — | 58313 | — |
| `CVXQP1_L` | Ottimo verificato | Limite 60 s | `3.54e-10` | — | ≈26904 | — |
| `CVXQP1_M` | Ottimo verificato | Ottimo verificato | `5.25e-10` | `5.52e-11` | **29.042** | 40.533 |
| `CVXQP1_S` | Ottimo verificato | Ottimo verificato | `6.71e-12` | `4.58e-10` | **0.47325** | 0.93333 |
| `CVXQP2_L` | Ottimo verificato | Ottimo verificato | `1.79e-10` | `1.06e-11` | **14375** | 26738 |
| `CVXQP2_M` | Ottimo verificato | Ottimo verificato | `1.63e-10` | `1.05e-10` | **24.189** | 28.107 |
| `CVXQP2_S` | Ottimo verificato | Ottimo verificato | `3.98e-10` | `1.02e-09` | **0.40942** | 0.75783 |
| `CVXQP3_L` | Ottimo verificato | Ottimo verificato | `2.25e-10` | `9.06e-09` | 21738 | **8998.7** |
| `CVXQP3_M` | Ottimo verificato | Ottimo verificato | `1.53e-10` | `7.08e-09` | **45.286** | 57.457 |
| `CVXQP3_S` | Ottimo verificato | Ottimo verificato | `6.65e-13` | `4.23e-10` | **0.67888** | 1.03579 |
| `DPKLO1` | Ottimo verificato | KKT fuori tolleranza | `9.87e-12` | `4.25e-06` | ≈1.3463 | — |
| `DTOC3` | Ottimo verificato | Errore solver | `3.73e-10` | — | ≈1972.6 | — |
| `DUAL1` | Ottimo verificato | Ottimo verificato | `1.49e-14` | `7.19e-09` | **0.27204** | 1.1444 |
| `DUAL2` | Ottimo verificato | Ottimo verificato | `1.40e-14` | `3.41e-09` | **0.61346** | 1.5555 |
| `DUAL3` | Ottimo verificato | Ottimo verificato | `2.44e-14` | `3.15e-09` | **1.0662** | 1.7742 |
| `DUAL4` | Ottimo verificato | Ottimo verificato | `9.40e-15` | `2.00e-09` | **0.20867** | 1.13 |
| `DUALC1` | Ottimo verificato | Ottimo verificato | `1.39e-10` | `6.81e-12` | **0.23487** | 0.66133 |
| `DUALC2` | Ottimo verificato | Ottimo verificato | `1.62e-09` | `1.57e-11` | **0.15671** | 0.59696 |
| `DUALC5` | Ottimo verificato | Ottimo verificato | `4.07e-09` | `6.30e-11` | **0.091583** | 0.58775 |
| `DUALC8` | Ottimo verificato | Ottimo verificato | `9.54e-10` | `1.88e-12` | **0.20471** | 0.96329 |
| `EXDATA` | Ottimo verificato | KKT fuori tolleranza | `2.03e-13` | `2.41e-05` | 836.03 | — |
| `GENHS28` | Ottimo verificato | KKT fuori tolleranza | `3.31e-14` | `1.62e-08` | ≈0.062833 | — |
| `GOULDQP2` | Ottimo verificato | KKT fuori tolleranza | `1.05e-09` | `5.93e-03` | ≈1.4454 | — |
| `GOULDQP3` | Ottimo verificato | KKT fuori tolleranza | `5.94e-12` | `2.03e-07` | ≈1.3195 | — |
| `HS118` | Ottimo verificato | KKT fuori tolleranza | `7.40e-13` | `3.15e-06` | ≈0.040916 | — |
| `HS21` | Ottimo verificato | KKT fuori tolleranza | `1.37e-14` | `3.85e-07` | ≈0.018958 | — |
| `HS268` | Ottimo verificato | Ottimo verificato | `2.60e-10` | `2.14e-10` | ≈0.053167 | ≈0.39871 |
| `HS35` | Ottimo verificato | KKT fuori tolleranza | `1.86e-10` | `2.61e-08` | ≈0.03875 | — |
| `HS35MOD` | Ottimo verificato | KKT fuori tolleranza | `1.93e-09` | `2.82e-08` | ≈0.037625 | — |
| `HS51` | Ottimo verificato | KKT fuori tolleranza | `4.89e-14` | `7.14e-08` | ≈0.041541 | — |
| `HS52` | Ottimo verificato | KKT fuori tolleranza | `2.04e-14` | `2.88e-08` | ≈0.039458 | — |
| `HS53` | Ottimo verificato | KKT fuori tolleranza | `1.01e-11` | `3.88e-08` | ≈0.0835 | — |
| `HS76` | Ottimo verificato | KKT fuori tolleranza | `9.83e-13` | `8.35e-08` | ≈0.0475 | — |
| `HUES-MOD` | Ottimo verificato | Lettura | `3.98e-14` | — | 0.40004 | — |
| `HUESTIS` | Ottimo verificato | Lettura | `3.89e-14` | — | 0.40837 | — |
| `KSIP` | Ottimo verificato | Lettura | `7.75e-16` | — | 0.13867 | — |
| `LASER` | Ottimo verificato | Modello diverso | `3.13e-09` | — | 7686.4 | — |
| `LISWET1` | Ottimo verificato | KKT fuori tolleranza | `5.66e-11` | `3.87e-06` | 28.968 | — |
| `LISWET10` | Ottimo verificato | KKT fuori tolleranza | `5.31e-11` | `1.63e-05` | 31.143 | — |
| `LISWET11` | Ottimo verificato | KKT fuori tolleranza | `1.16e-11` | `6.60e-04` | 24.319 | — |
| `LISWET12` | Ottimo verificato | KKT fuori tolleranza | `4.11e-10` | `1.20e-05` | 51.924 | — |
| `LISWET2` | Ottimo verificato | KKT fuori tolleranza | `1.85e-12` | `2.00e-07` | 20.738 | — |
| `LISWET3` | Ottimo verificato | KKT fuori tolleranza | `9.91e-14` | `1.45e-03` | 16.840 | — |
| `LISWET4` | Ottimo verificato | KKT fuori tolleranza | `7.56e-14` | `1.54e-04` | 17.517 | — |
| `LISWET5` | Ottimo verificato | KKT fuori tolleranza | `7.21e-13` | `4.35e-05` | 16.778 | — |
| `LISWET6` | Ottimo verificato | KKT fuori tolleranza | `1.14e-13` | `1.60e-03` | 18.664 | — |
| `LISWET7` | Ottimo verificato | KKT fuori tolleranza | `4.16e-10` | `3.27e-06` | 54.202 | — |
| `LISWET8` | Ottimo verificato | KKT fuori tolleranza | `1.99e-10` | `2.36e-04` | 53.137 | — |
| `LISWET9` | Ottimo verificato | KKT fuori tolleranza | `2.43e-10` | `2.37e-06` | 49.807 | — |
| `LOTSCHD` | Ottimo verificato | KKT fuori tolleranza | `1.52e-12` | `1.10e-07` | ≈0.057208 | — |
| `MOSARQP1` | Ottimo verificato | Errore solver | `5.07e-09` | — | ≈10.427 | — |
| `MOSARQP2` | Ottimo verificato | Limite 60 s | `1.38e-09` | — | ≈33.661 | — |
| `POWELL20` | Ottimo verificato | KKT fuori tolleranza | `5.97e-10` | `2.00e-07` | 57.405 | — |
| `PRIMAL1` | Ottimo verificato | Ottimo verificato | `1.21e-14` | `1.85e-09` | **0.32746** | 11.724 |
| `PRIMAL2` | Ottimo verificato | Ottimo verificato | `1.03e-14` | `1.80e-09` | **0.67262** | 27.065 |
| `PRIMAL3` | Ottimo verificato | Ottimo verificato | `1.50e-14` | `7.29e-09` | **1.2917** | 75.892 |
| `PRIMAL4` | Ottimo verificato | KKT fuori tolleranza | `9.69e-15` | `5.09e-08` | ≈0.40463 | — |
| `PRIMALC1` | Ottimo verificato | KKT fuori tolleranza | `7.78e-10` | `1.73e-03` | ≈0.82287 | — |
| `PRIMALC2` | Ottimo verificato | KKT fuori tolleranza | `3.08e-10` | `6.29e-04` | 0.622 | — |
| `PRIMALC5` | Ottimo verificato | KKT fuori tolleranza | `1.74e-10` | `4.94e-05` | ≈0.86983 | — |
| `PRIMALC8` | Ottimo verificato | KKT fuori tolleranza | `1.21e-11` | `5.99e-03` | ≈1.0118 | — |
| `Q25FV47` | Ottimo verificato | Limite 60 s | `5.11e-11` | — | ≈56161 | — |
| `QADLITTL` | Ottimo verificato | KKT fuori tolleranza | `9.53e-10` | `4.99e-08` | 0.372 | — |
| `QAFIRO` | Ottimo verificato | KKT fuori tolleranza | `1.84e-09` | `4.70e-05` | ≈0.16437 | — |
| `QBANDM` | Ottimo verificato | KKT fuori tolleranza | `3.70e-09` | `6.75e-06` | 3.928 | — |
| `QBEACONF` | Ottimo verificato | KKT fuori tolleranza | `4.08e-11` | `1.98e-05` | 21.732 | — |
| `QBORE3D` | Ottimo verificato | KKT fuori tolleranza | `1.69e-09` | `7.25e-03` | ≈3.5146 | — |
| `QBRANDY` | Ottimo verificato | KKT fuori tolleranza | `3.60e-09` | `5.75e-05` | ≈12.62 | — |
| `QCAPRI` | Ottimo verificato | Errore solver | `9.04e-09` | — | 1754.23 | — |
| `QE226` | Ottimo verificato | Errore solver | `7.98e-11` | — | 55.965 | — |
| `QETAMACR` | Ottimo verificato | KKT fuori tolleranza | `3.45e-12` | `3.44e-08` | 13.770 | — |
| `QFFFFF80` | Ottimo verificato | KKT fuori tolleranza | `4.53e-09` | `1.40e-02` | 52.452 | — |
| `QFORPLAN` | Ottimo verificato | KKT fuori tolleranza | `5.55e-09` | `6.47e-07` | 80.681 | — |
| `QGFRDXPN` | Ottimo verificato | KKT fuori tolleranza | `1.05e-09` | `4.36e-08` | 5.36671 | — |
| `QGROW15` | Ottimo verificato | Errore solver | `6.19e-09` | — | 23.876 | — |
| `QGROW22` | Ottimo verificato | Errore solver | `4.37e-09` | — | 39.964 | — |
| `QGROW7` | Ottimo verificato | Errore solver | `2.31e-09` | — | 39.172 | — |
| `QISRAEL` | Ottimo verificato | KKT fuori tolleranza | `1.06e-10` | `1.50e-06` | 9.641 | — |
| `QPCBLEND` | Ottimo verificato | Ottimo verificato | `4.34e-09` | `2.88e-10` | **1.0353** | 1.5437 |
| `QPCBOEI1` | Ottimo verificato | KKT fuori tolleranza | `1.78e-11` | `2.78e-08` | ≈5.9948 | — |
| `QPCBOEI2` | Ottimo verificato | KKT fuori tolleranza | `2.55e-09` | `4.40e-08` | 3.520 | — |
| `QPCSTAIR` | Ottimo verificato | Limite 60 s | `1.88e-09` | — | 84.051 | — |
| `QPILOTNO` | Ottimo verificato | Errore solver | `2.75e-10` | — | 4358.6 | — |
| `QPTEST` | Ottimo verificato | KKT fuori tolleranza | `1.61e-12` | `1.50e-08` | ≈0.043791 | — |
| `QRECIPE` | Ottimo verificato | KKT fuori tolleranza | `2.74e-09` | `4.84e-06` | 11.7415 | — |
| `QSC205` | Ottimo verificato | KKT fuori tolleranza | `2.54e-10` | `3.69e-07` | 1.940 | — |
| `QSCAGR25` | Ottimo verificato | Errore solver | `2.33e-10` | — | ≈24.931 | — |
| `QSCAGR7` | Ottimo verificato | KKT fuori tolleranza | `9.09e-13` | `6.36e-07` | 0.72033 | — |
| `QSCFXM1` | Ottimo verificato | KKT fuori tolleranza | `1.04e-09` | `3.64e-06` | 199.65 | — |
| `QSCFXM2` | Ottimo verificato | KKT fuori tolleranza | `5.82e-11` | `4.13e-06` | 194.59 | — |
| `QSCFXM3` | Ottimo verificato | KKT fuori tolleranza | `1.31e-11` | `5.47e-06` | 702.54 | — |
| `QSCORPIO` | Ottimo verificato | Ottimo verificato | `3.30e-09` | `2.89e-09` | **0.86692** | 1.95 |
| `QSCRS8` | Ottimo verificato | KKT fuori tolleranza | `7.96e-09` | `2.50e-05` | 81.449 | — |
| `QSCSD1` | Ottimo verificato | KKT fuori tolleranza | `6.59e-09` | `1.30e-08` | ≈2.489 | — |
| `QSCSD6` | Ottimo verificato | KKT fuori tolleranza | `7.46e-10` | `2.99e-08` | 13.329 | — |
| `QSCSD8` | Ottimo verificato | Limite 60 s | `3.37e-09` | — | 100.171 | — |
| `QSCTAP1` | Ottimo verificato | KKT fuori tolleranza | `8.00e-10` | `2.52e-08` | 1.357 | — |
| `QSCTAP2` | Ottimo verificato | Errore solver | `1.60e-11` | — | ≈9.4032 | — |
| `QSCTAP3` | Ottimo verificato | Errore solver | `5.31e-13` | — | ≈9.1156 | — |
| `QSEBA` | Ottimo verificato | KKT fuori tolleranza | `1.80e-09` | `3.91e-07` | ≈49.548 | — |
| `QSHARE1B` | Ottimo verificato | Errore solver | `6.22e-09` | — | 3.539 | — |
| `QSHARE2B` | Ottimo verificato | KKT fuori tolleranza | `2.27e-13` | `7.72e-08` | 1.0856 | — |
| `QSHELL` | Ottimo verificato | KKT fuori tolleranza | `3.09e-11` | `1.02e-08` | 30.342 | — |
| `QSHIP04L` | Ottimo verificato | Ottimo verificato | `1.34e-11` | `9.67e-10` | **27.767** | 35.980 |
| `QSHIP04S` | Ottimo verificato | Ottimo verificato | `7.61e-11` | `9.71e-10` | 19.430 | 17.736 |
| `QSHIP08L` | Ottimo verificato | Ottimo verificato | `7.71e-09` | `5.05e-10` | 14369 | **143.48** |
| `QSHIP08S` | Ottimo verificato | Ottimo verificato | `1.31e-10` | `5.12e-10` | **25.375** | 49.065 |
| `QSHIP12L` | Ottimo verificato | Ottimo verificato | `8.11e-10` | `1.40e-09` | 21723 | **174.53** |
| `QSHIP12S` | Ottimo verificato | Ottimo verificato | `3.75e-12` | `1.57e-09` | **25.804** | 62.368 |
| `QSIERRA` | Ottimo verificato | Errore solver | `4.08e-10` | — | 108.125 | — |
| `QSTAIR` | Ottimo verificato | Errore solver | `6.82e-12` | — | 166.61 | — |
| `QSTANDAT` | Ottimo verificato | KKT fuori tolleranza | `1.19e-12` | `1.61e-05` | ≈16.419 | — |
| `S268` | Ottimo verificato | Ottimo verificato | `2.60e-10` | `2.14e-10` | ≈0.053666 | ≈0.32175 |
| `STADAT1` | Ottimo verificato | KKT fuori tolleranza | `2.39e-09` | `1.00e+00` | 22.0248 | — |
| `STADAT2` | Ottimo verificato | KKT fuori tolleranza | `3.20e-09` | `1.79e-04` | 37.4678 | — |
| `STADAT3` | Ottimo verificato | Errore solver | `8.25e-11` | — | 69.8285 | — |
| `STCQP1` | Ottimo verificato | Ottimo verificato | `3.09e-10` | `1.66e-09` | **28.977** | 25972 |
| `STCQP2` | Ottimo verificato | KKT fuori tolleranza | `3.95e-11` | `1.33e-08` | 79.407 | — |
| `TAME` | Ottimo verificato | KKT fuori tolleranza | `6.99e-12` | `5.00e-08` | ≈0.031292 | — |
| `UBH1` | Ottimo verificato | Limite 60 s | `1.15e-10` | — | 44.043 | — |
| `VALUES` | Ottimo verificato | KKT fuori tolleranza | `1.34e-12` | `4.28e-08` | ≈36.031 | — |
| `YAO` | Ottimo verificato | KKT fuori tolleranza | `1.54e-13` | `1.97e-07` | 6.130 | — |
| `ZECEVIC2` | Ottimo verificato | KKT fuori tolleranza | `4.82e-13` | `6.10e-08` | ≈0.060833 | — |

## 1. Come si esegue

```sh
make -s bench              # costruisce out/bench/{solve_mps,conic_bench,...}
python3 bench/bench_all.py # TABELLA UNICA: PrimalSolver | HiGHS | Clarabel | SCS | SCIP
python3 bench/run_bench.py # solo LP/QP/MILP: PrimalSolver | HiGHS | SCIP
```

- **`bench_all.py` è la tabella canonica**: LP/QP/MILP (istanze MPS generate) +
  SOCP/SDP (famiglie a forma chiusa), con tutti i riferimenti aperti che
  accettano la classe. Clarabel entra su LP/QP via conversione conica (cono
  zero per le uguaglianze, non negativo per ogni riga e ogni bound finito) e su
  SOCP/SDP via `conic_ref`; **non ha supporto intero**, quindi su MILP è `N/A`
  (come SCS). HiGHS/SCIP sono `N/A` sulle righe coniche. Ogni obiettivo dei
  solver che hanno girato è incrociato e un mismatch è riportato su stderr.

- **PrimalSolver** è pilotato da `out/bench/solve_mps`: legge MPS/LP/CBF, stampa
  `rc,nvar,ncon,obj,seconds`. Il tempo copre **solo `PRIMAL_optimize`** (I/O
  escluso).
- **HiGHS**: via `highspy` se installato, altrimenti via **SciPy**
  (`scipy.optimize.linprog` per LP, `scipy.optimize.milp` per MIP — entrambi
  avvolgono HiGHS). Il fallback legge l'MPS con `bench/mps_reader.py`.
- **SCIP**: via `pyscipopt` se installato (altrimenti `N/A`).
- **Istanze**: `python3 bench/gen_instances.py` (LP/QP/MILP deterministiche,
  seed fisso) e `python3 bench/fetch_netlib.py` (netlib piccole). Finiscono in
  `bench/instances/` (gitignorata, riproducibile).
- Le due colonne di **corretta lettura** sono: `obj` di PrimalSolver vs `obj`
  di HiGHS (mismatch = errore nel lettore o nell'uno dei solver; il runner lo
  segnala su stderr).

## 2. Tabella unica — `bench_all.py` (2026-10-03)

macOS arm64, `-O2`, stessa macchina. Comando dalla root dopo la
[configurazione dell'ambiente](docs/benchmarks.md#reproduce):
`make bench && out/benchmark-venv/bin/python bench/bench_all.py`.
Tempo = sola chiamata di solve. `obj` verificato identico fra i solver che hanno girato
(cross-check su stderr, verde). Clarabel 0.11.1, SCS 3.3.1, HiGHS via SciPy, SCIP via PySCIPOpt.
LP/QP/MILP istanze MPS generate, SOCP/SDP famiglie a forma chiusa (`d=4..22`).

| istanza | classe | vars×cons | nnz | PrimalSolver (s) | HiGHS (s) | Clarabel (s) | SCS (s) | SCIP (s) | obj |
|---|---|---|---|---|---|---|---|---|---|
| lp_50x25 | lp | 50×25 | 171 | 0.0011 | 0.0034 | 0.0002 | N/A | N/A | 64.1886 |
| lp_100x50 | lp | 100×50 | 576 | 0.0014 | 0.0018 | 0.0007 | N/A | N/A | 121.946 |
| lp_200x100 | lp | 200×100 | 2120 | 0.0061 | 0.0038 | 0.0021 | N/A | N/A | 284.367 |
| lp_400x200 | lp | 400×200 | 8026 | 0.0318 | 0.0122 | 0.0120 | N/A | N/A | 546.481 |
| qp_50x25 | qp | 50×25 | 1445 | 0.0016 | N/A | 0.0004 | N/A | N/A | 12.8014 |
| qp_100x50 | qp | 100×50 | 5631 | 0.0068 | N/A | 0.0022 | N/A | N/A | 26.4052 |
| qp_200x100 | qp | 200×100 | 22212 | 0.0451 | N/A | 0.0074 | N/A | N/A | 55.9929 |
| milp_40x20 | milp | 40×20 | 139 | 0.2849 | N/A | N/A | N/A | 0.1507 | 143.955 |
| milp_60x30 | milp | 60×30 | 260 | 1.0070 | N/A | N/A | N/A | 0.2581 | 200.846 |
| milp_80x40 | milp | 80×40 | 460 | 3.0443 | N/A | N/A | N/A | 0.9893 | 277.019 |
| socp_40 | socp | 40×1 | - | 0.0004 | N/A | 0.0001 | 0.0009 | N/A | 0.707107 |
| socp_120 | socp | 120×1 | - | 0.0016 | N/A | 0.0002 | 0.0007 | N/A | 0.707107 |
| socp_200 | socp | 200×1 | - | 0.0030 | N/A | 0.0004 | 0.0010 | N/A | 0.707107 |
| sdp_4 | sdp | 4×4 | - | 0.0009 | N/A | 0.0002 | 0.0002 | N/A | -9.83233 |
| sdp_5 | sdp | 5×5 | - | 0.0003 | N/A | 0.0001 | 0.0002 | N/A | -4.79948 |
| sdp_6 | sdp | 6×6 | - | 0.0006 | N/A | 0.0002 | 0.0002 | N/A | -10.2438 |
| sdp_7 | sdp | 7×7 | - | 0.0018 | N/A | 0.0003 | 0.0004 | N/A | -8.18613 |
| sdp_8 | sdp | 8×8 | - | 0.0010 | N/A | 0.0004 | 0.0005 | N/A | -22.165 |
| sdp_9 | sdp | 9×9 | - | 0.0016 | N/A | 0.0005 | 0.0004 | N/A | -17.0048 |
| sdp_10 | sdp | 10×10 | - | 0.0021 | N/A | 0.0007 | 0.0007 | N/A | -31.7195 |
| sdp_11 | sdp | 11×11 | - | 0.0029 | N/A | 0.0010 | 0.0016 | N/A | -20.5753 |
| sdp_12 | sdp | 12×12 | - | 0.0056 | N/A | 0.0016 | 0.0009 | N/A | -44.5174 |
| sdp_13 | sdp | 13×13 | - | 0.0049 | N/A | 0.0018 | 0.0010 | N/A | -38.7212 |
| sdp_14 | sdp | 14×14 | - | 0.0184 | N/A | 0.0020 | 0.0010 | N/A | -74.2121 |
| sdp_15 | sdp | 15×15 | - | 0.0078 | N/A | 0.0023 | 0.0013 | N/A | -51.0706 |
| sdp_16 | sdp | 16×16 | - | 0.0194 | N/A | 0.0032 | 0.0014 | N/A | -69.7722 |
| sdp_17 | sdp | 17×17 | - | 0.0157 | N/A | 0.0040 | 0.0017 | N/A | -38.8839 |
| sdp_18 | sdp | 18×18 | - | 0.0195 | N/A | 0.0043 | 0.0020 | N/A | -78.2696 |
| sdp_19 | sdp | 19×19 | - | 0.0628 | N/A | 0.0041 | 0.0019 | N/A | -123.432 |
| sdp_20 | sdp | 20×20 | - | 0.0444 | N/A | 0.0064 | 0.0023 | N/A | -140.192 |
| sdp_21 | sdp | 21×21 | - | 0.0317 | N/A | 0.0086 | 0.0037 | N/A | -93.0904 |
| sdp_22 | sdp | 22×22 | - | 0.0363 | N/A | 0.0102 | 0.0081 | N/A | -149.613 |

> **Nota di misura (2026-10-03, run unico, load ~5)**: l'intera tabella è **una**
> esecuzione di `bench_all.py` dopo i tre fix della sessione (Jacobi, cache AMD
> LP/QP, floor SDP) e il percorso HSD dedicato. Rispetto alla baseline di inizio
> sessione: `sdp_22` **0.199 → 0.036 s (5.5×)**, `lp_400x200` **0.081 → 0.032 s
> (2.5×)**, `sdp_20` 0.120 → 0.044. Obiettivi incrociati con tutti i reference.

**Lettura**:
- **SOCP**: `socp_200` sceso da 0.0136 s a **~0.0027 s** (~5× più veloce) grazie al
  routing sparso, a `spchol_factor_ord` con riparazione per pivot `fail_dj` e
  (2026-10-03) alla **cache dell'ordinamento AMD**: `H = G'Q(w)^{-1}G` ha un
  pattern costante fra le iterazioni (misurato: CSC byte-identico dalla seconda
  iterazione in poi), quindi l'AMD si calcola una volta invece che a ogni
  iterazione. Misura interleaved (binari `cb_base`/`cb_new`, 8 coppie, mediana):
  **0.0036 → 0.0031 s, 1.14×** (macchina carica, load ~4.5); il valore in tabella
  è la baseline quieta 0.0031 / 1.14. Il divario verso Clarabel (0.0004 s) scende
  da ~34× a **~7×**.
- **QP**: `qp_200x100` a **0.0411 s** (era 0.256 s prima del ripristino del percorso denso);
  Clarabel resta ~6.5× più veloce.
- **LP**: `lp_400x200` a **0.0813 s**, HiGHS e Clarabel ~7.5× più veloci (0.011 s).
- **SDP**: esteso fino a **d=22** (0.199 s). L'intera famiglia d=4..22 converge (`rc=0`);
  d=8, che prima falliva con `rc=1007`, ora chiude in **0.0012 s**.
- **MILP**: confrontato anche con SCIP (0.13–0.92 s vs 0.27–2.79 s di PrimalSolver).

### Profilazione 2026-10-03 — dove sta *davvero* il divario (corregge una diagnosi)

Profilo `sample` (macOS, 1 ms) sui due loop di `bench/*.c`, e conteggio degli
iterati con `GMB_DBG`. **Le due diagnosi circolanti erano sbagliate.**

- **SDP: il KKT non è denso-275.** `GMB_DBG=1 sdp_sweep 22 22` stampa
  `[kkt] pass=0 n=22` — `Nsys = 22`, non 275. Le 253 entrate bar di un blocco
  d=22 **non** entrano nel sistema: sono eliminate nella Schur `Kpp` con lo
  scaling NT (`Mt`), come dice il commento di `sdp.c`. La LU densa è 22×22
  (~3.5k flop) e nel profilo vale **8 campioni su 5083** (`dmat_lu_solve_comp`).
- **SDP: non si fattorizza due volte.** `[kkt] pass=1 n=22 reuse=1` su *ogni*
  iterazione: la LU del predittore è già riusata nel correttore (F17). Le **142**
  righe `pass=0` sono **142 iterazioni**, non 142 fattorizzazioni di una matrice
  grande. Su d=22 `dmat_lu_factor` non compare nel profilo.
- **SDP: il divario è la convergenza.** Clarabel risolve d=22 in **10 iterazioni**
  (verbose), Primal in **142**: la traccia `it=` mostra ~120 iterazioni di passo
  minuscolo (`mu` 1.4 → 0.036, passo `ap·ad`≪1) e poi uno sblocco a `it=126`
  (`mu` 0.036 → 0.011 → 2e-7 in 10 iterazioni). Profilo del tempo: `sdp_ipm_run`
  38%, `min_eig` (line search PSD) **28%**, `dmat_eig_jacobi` (scaling NT) **23%**,
  LU ≈ 0. La leva è **Fase C** (HSD/step/terminazione), non Fase S.
- **SOCP: da un singolo fallback LU, non dall'AMD per iterazione.** Profilo di
  `socp_200`: `splu_factor_ord` **54%**, `sym_amd` **14%**, `sym_rcm_order` 4%.
  L'NT tiene 11 iterazioni e **una** (it=11) cade al LU aumentato, che da solo è
  metà del solve (il commento in `socp.c` lo diceva già: ~65× un'iterazione NT).
  Cache dell'AMD = 1.14×; il grosso restante sarebbe evitare quel fallback con
  regolarizzazione dinamica del KKT (come Clarabel).

**Metodo**: `sample <pid> 5 -file out.txt` su un probe `/tmp` che ripete il caso
5000 volte, e `GMB_DBG`/`GMB_DBG_NT` per i conteggi. Fasi con `[phase]`
(conversione 0.0000 s su SDP d=22: F19 confermato).

### Fix 2026-10-03 (kernel Jacobi, SDP) — 1.38× sulla famiglia d=4..22

Le due copie del Jacobi (`dmat_eig_jacobi` in `linalg.c`, `min_eig` in `sdp.c`)
aggiornavano per rotazione le due righe **e** le due colonne di `W`. Con `W`
simmetrica la metà off-diagonale è la trasposta: se ne scrive una e si specchia
(metà dell'aritmetica, stessa trasformata). Diagonale via `h = t·a_pq`.

| | base | nuovo | ratio |
|---|---:|---:|---:|
| famiglia d=4..22 (min di 4) | 1.08 s | 0.79 s | **1.38×** |
| d=20 | 0.242 s | 0.083 s | 2.90× |
| d=22 | 0.409 s | 0.300 s | 1.36× |
| d=14 | 0.0107 s | 0.0329 s | **0.32×** |

*(misure del 2026-10-03 con load ~19: i numeri assoluti sono gonfiati ~2×; i
rapporti sono interleaved base/nuovo e reggono. Il `min` su più run non recupera
perché il carico era sostenuto.)*

**Il guadagno per taglia non è uniforme**: la perturbazione di arrotondamento
(~1e-14, verificata da un oracolo su matrici casuali) cambia *quale* traiettoria
SDP cade nel congelamento — d=14 stalla a `it=32` e ci mette 3× di più, d=20
guadagna 2.9×. È la non-riproducibilità già nota (T81/T91 asseriscono l'esito,
non la rotta). **Costo (risolto)**: `T197` (HSD opt-in, issue #11) era a 2 FAIL;
il percorso dedicato `3b356f4` gli ridà l'eigensolver two-sided calibrato
(`dmat_eig_jacobi_twosided`), la produzione tiene il one-sided — suite **5030/0**.

**Floor di centratura rimosso per blocchi molto grandi (`c689f42`)**: il floor
`sigma ≥ 0.3` (per `maxd ≥ 8`) tiene centrale un iterato PSD degenere ma su un
blocco grande rank-1 fa **strisciare** il solve. `sdp_sweep 22`: **110 iterazioni
col floor, 28 senza** — `0.144 → 0.036 s` (**4×**), obiettivo invariato a 1e-6
relativo. Disattivato per `maxd ≥ 22` (d=8..21 restano a 0.3). La soglia è
conservativa di proposito: l'effetto è **caotico per taglia** — `sigma=0` rallenta
anche d=21 e diversi d piccoli, e fa convergere `T96 C2` (che il test documenta
come non risolto). Suite **5030/0** (percorso dedicato `3b356f4`). La cura vera è il
neighbourhood/step adattivo (F4/HSD).

### Fix 2026-10-03 (IPM sparso) — cache AMD: 2.5–2.9× sugli LP

`factor_K` (`ipm.c`) ricostruisce `K = A·Θ·A' + δI` e ne chiedeva l'ordinamento
AMD a ogni chiamata — **fino a 6 per iterazione** con l'escalation di `δ`. Il
profilo di `lp_400x200` mostrava **`sym_amd` al 60%+** (`spchol_factor_nat` 22%,
`factor_K` 3%). Il pattern di `K` è fisso (Θ e δ toccano solo i **valori**),
quindi l'ordine si calcola una volta e si riusa (`spchol_order` +
`spchol_factor_perm`), lo stesso meccanismo del SOCP.

| istanza | base (s) | nuovo (s) | ratio |
|---|---:|---:|---:|
| lp_400x200 | 0.087 | 0.032 | **2.7×** |
| lp_200x100 | 0.0143 | 0.0057 | 2.5× |
| lp_100x50 | 0.0039 | 0.0020 | 2.0× |
| qp_200x100 | 0.0442 | 0.0384 | ~1.15× |

*(interleaved base/new, mediana di 7; obiettivi identici; la macchina era sotto
carico ~2× — i rapporti reggono, gli assoluti in tabella sono la baseline quieta
divisa per il rapporto)*. Il QP beneficia meno: `spchol_from_dense` usa l'ordine
naturale quando `K` è denso (`Kp[m]·4 > m(m+1)/2`), e i QP cablati hanno `K`
denso. Suite **5030/0**.

## 2-hist. Risultati misurati — 2026-09-24

macOS arm64, `-O2`, singola esecuzione, tempo = sola chiamata di solve.
PrimalSolver = `out/bench/solve_mps`; HiGHS = SciPy 1.18 (nessun `highspy`).

| istanza | classe | vars × cons | PrimalSolver (s) | HiGHS (s) | HiGHS/PS | obj |
|---|---|---|---|---|---|---|
| lp_50x25 | lp | 50 × 25 | 0.0010 | 0.0019 | 0.6× | OK |
| lp_100x50 | lp | 100 × 50 | 0.0147 | 0.0034 | 4.3× | OK |
| lp_200x100 | lp | 200 × 100 | 0.1445 | 0.0058 | 24.9× | OK |
| lp_400x200 | lp | 400 × 200 | 1.7324 | 0.0160 | 108× | OK |
| milp_40x20 | milp | 40 × 20 | 0.3065 | 0.0447 | 6.9× | OK |
| milp_60x30 | milp | 60 × 30 | 0.9366 | 0.1153 | 8.1× | OK |
| milp_80x40 | milp | 80 × 40 | 2.5786 | 0.3428 | 7.5× | OK |
| afiro | netlib | 32 × 27 | 0.0002 | 0.0017 | 0.1× | OK |
| sc50a | netlib | 48 × 50 | 0.0004 | 0.0019 | 0.2× | OK |
| sc50b | netlib | 48 × 50 | 0.0004 | 0.0018 | 0.2× | OK |
| kb2 | netlib | 41 × 43 | 0.0005 | 0.0019 | 0.2× | OK |
| blend | netlib | 83 × 74 | 0.0023 | 0.0023 | 1.0× | OK |
| share2b | netlib | 79 × 96 | 0.0053 | 0.0033 | 1.6× | OK |
| sc105 | netlib | 103 × 105 | 0.0026 | 0.0026 | 1.0× | OK |
| stocfor1 | netlib | 111 × 117 | 0.0031 | 0.0025 | 1.2× | OK |
| adlittle | netlib | 97 × 56 | 0.0052 | 0.0023 | 2.3× | OK |
| sc205 | netlib | 203 × 205 | 0.0193 | 0.0037 | 5.2× | OK |
| qp_50x25 | qp | 50 × 25 | 0.0017 | N/A | — | — |
| qp_100x50 | qp | 100 × 50 | 0.0268 | N/A | — | — |
| qp_200x100 | qp | 200 × 100 | 0.1693 | N/A | — | — |

**Validazione**: le 10 netlib hanno ottimo noto e **entrambi** i solver lo
riproducono (afiro −464.7531, adlittle 225494.9632, blend −30.8121,
share2b −415.7322, sc50a −64.5751, sc50b −70, sc105/sc205 −52.2021,
stocfor1 −41131.9762, kb2 −1749.9001). Il lettore `bench/mps_reader.py` è quindi
validato dai numeri.

**Lettura**: il **crossover** è intorno a **100–200 vincoli**. Sotto, PrimalSolver
è alla pari o più veloce (domina il costo fisso d'avvio); sopra, HiGHS guadagna e
a 400×200 è **108×**. Il **MILP** è ~**7×** a tutte le taglie (stessa B&B, non un
crollo asintotico). Il **QP** non è confrontabile via SciPy (nessun QP esposto).

**Caveat**: istanze piccole (tempi in ms, rumorosi), una sola esecuzione,
`scipy` aggiunge overhead di setup incluso nel tempo HiGHS, e **SDP / coni
exp-power restano senza baseline** (richiedono `clarabel`/`scs`, non installati).

### Risultati misurati — 2026-09-27 (dopo il lavoro velocità)

Stesso harness (`bench/run_bench.py`, macOS arm64, `-O2`), su `master`.

| istanza | classe | vars×cons | nnz | PrimalSolver (s) | HiGHS (s) | vs 2026-09-24 |
|---|---|---|---|---|---|---|
| lp_50x25 | lp | 50×25 | 171 | 0.002 | 0.006 | ≈ |
| lp_100x50 | lp | 100×50 | 576 | 0.003 | 0.003 | ~5× più veloce |
| lp_200x100 | lp | 200×100 | 2120 | 0.015 | 0.005 | ~10× |
| lp_400x200 | lp | 400×200 | 8026 | 0.096 | 0.016 | **~18×** (era 108× da HiGHS) |
| qp_50x25 | qp | 50×25 | 1445 | 0.002 | N/A | ≈ (era 0.0017) |
| qp_100x50 | qp | 100×50 | 5631 | 0.040 | N/A | ≈ (era 0.0268) |
| qp_200x100 | qp | 200×100 | 22212 | 0.267 | N/A | ≈ (era 0.169) |
| milp_40x20 | milp | 40×20 | 139 | 0.297 | 0.051 | ≈ |
| milp_60x30 | milp | 60×30 | 260 | 1.038 | 0.112 | ≈ |
| milp_80x40 | milp | 80×40 | 460 | 3.068 | 0.336 | ≈ |

**LP**: il crossover è sceso da ~400 vincoli a ~200 (il lavoro velocità: AMD
fill-reducing + soglia di routing). **QP**: la regressione da 40–180× (un QP puro
dirottato all'encoder RQUAD per il duale) è stata corretta — la via **densa** è di
nuovo il default, l'encoder resta opt-in con `GMB_QP_CONIC`. **MILP** invariato.

### Esperimento — forzare la via sparsa (2026-09-24)

Il routing LP (`primal.c` `std_route_method`) usa la via **sparsa** solo sopra
`m*n > 1.5e6`; a 200×100 (`2e4`) e 400×200 (`8e4`) resta sul **simplesso a
tableau denso**. Con l'hook opt-in `GMB_LP_SPARSE=1` (default off, come
`GMB_SOCP_SPARSE` per il conico) si forza la via sparsa:

| istanza | denso (s) | sparso (s) | HiGHS (s) | denso/HiGHS | sparso/HiGHS |
|---|---|---|---|---|---|
| lp_100x50 | 0.0115 | 0.0135 | 0.0034 | 3.4× | 4.0× (sparso peggio) |
| lp_200x100 | 0.1333 | 0.0819 | 0.0058 | 23× | 14× |
| lp_400x200 | 1.6274 | 0.5687 | 0.0160 | 102× | **36×** |

Obiettivi identici (leggera differenza all'ultima cifra, entrambi corretti).
`GMB_BENCH_NOSCALING`/`GMB_BENCH_NOPRESOLVE` **non** muovono la via sparsa
(0.567–0.573 s). **Conclusione**: forzare la via sparsa **chiude ~2.9× del
divario** (102×→36×) sui LP di taglia media, ma il residuo resta **algoritmico**
(IPM su equazioni normali vs simplesso duale iper-sparso di HiGHS), non di
routing. Il MILP non ne beneficia (le rilassate restano sul simplesso).


<a name="matrice-soc-exp"></a>

## 3-ter. SOC / EXP / misto contro Clarabel

### Verifica 2026-11-19 — le celle del README sono state rimisurate

Le tabelle del `README.md` (principale, mista e matrice SOC/EXP) portano ora le
misure di questa data, su un albero **pulito** di HEAD e con la stessa macchina
delle sezioni seguenti. Due esiti distinti.

**Tabella principale** (`tools/bench_repeat.py --runs 15`, 32 righe × 5 solver).
Obiettivi identici in tutte le righe; Primal minimo in **32 su 32**; i grassetti
del README restano corretti. Rispetto allo snapshot del 2026-11-12, Primal è
`0..-21.6%` (mediana `-10.4%`) — ma anche i riferimenti sono più veloci:
HiGHS `-17.4%`, SCIP `-16.6%`, Clarabel `-11.1%`, SCS `-11.4%`. Poiché HiGHS e
SCIP sono binari che questo repository non compila, quella quota è **stato
dell'host**, non codice: una singola tabella per sessione è confrontabile, due
sessioni no.

**Matrice SOC/EXP/mista** (`bench/pexp_matrix.py --only family --runs 21`).
Le celle del 2026-11-18 non erano riproducibili dall'harness del repository:
misurate oggi danno `+16..+47%` (per esempio EXP10 `0.017 -> 0.023`, Mixed80
`0.031 -> 0.040`). Escluse per misura tre spiegazioni: il codice del solver è
identico (`git diff b5e2029 HEAD -- '*.c'` tocca solo i generatori di figure),
il livello di ottimizzazione non chiude il divario (`-O3` dà gli stessi tempi),
la rotta e i passi sono quelli attesi (`reduced Newton`, `it` 7/8/4/4, ordine
8). Restano due cause, entrambe di **misura**, non di solver:

1. **Il runner accendeva `GMB_DBG` anche nelle run di tempo** e la traccia è
   scritta **dentro** la solve: il valore pubblicato era gonfiato del 20-35%, e
   il README dichiarava «tracing disabled» mentre la harness non lo faceva. Ora
   `pexp_matrix.py` fa le run di tempo senza tracing e prende rotta/iterazioni
   da **una** run tracciata, che non entra nella mediana (`pexp_matrix.py`, run
   `--only family --runs 21`: EXP10 `0.023`, EXP80 `0.040`);
2. **La provenienza**: le cifre del 2026-11-18 venivano da una harness locale
   (`out/f266/integrated.py`, citata da F266 nel log dei tentativi) e non dal
   runner del repository, che il README citava come generatore. Il punto 1
   spiega una parte del divario, non tutto: dopo la correzione il residuo è
   ancora `+18..+44%` sulla matrice, e resta attribuito alla harness locale.

Il verdetto non cambia: con i numeri di oggi la matrice resta `0.04x-0.20x` di
Clarabel, cioè 5-25× più veloce — non 5-50× come era stampato. Il caso a 240
blocchi riproduce (`0.241 ms` Primal, `5.186 ms` Clarabel, mediane di 21 e 5
run). Le sezioni `### Newton ridotto ...` che seguono restano il **record
storico** delle misure del 2026-11-18 con le loro baseline: non vanno
riscritte, e i loro "prima/dopo" non sono celle del README.

### Newton ridotto per EXP, 2026-11-18

Il confronto completo è nel [README](README.md#soc-exponential-and-mixed-cone-matrix).
Qui la baseline è `fdf6473`. I tempi sono le mediane di due serie da 21
prove intercalate sullo stesso problema, in ms e con tracing disabilitato.
Il generatore è `bench/pexp_matrix.c` e il modello Clarabel è costruito da
`bench/pexp_matrix.py`. Primal usa `1e-8` e Clarabel 0.11.1 usa `1e-9`
con un thread. Il tempo di Primal misura `PRIMAL_optimize`; quello di
Clarabel comprende la costruzione del solver.

| Blocchi EXP | Primal prima | Primal dopo | Clarabel | Passi Newton |
|---:|---:|---:|---:|---:|
| 10 | 0.410 | **0.019** | 0.202 | 7 |
| 20 | 0.410 | **0.021** | 0.259 | 8 |
| 40 | 0.689 | **0.026** | 0.393 | 4 |
| 80 | 1.036 | **0.034** | 0.662 | 4 |

Gli EXP della matrice passano da sistemi KKT di ordine 46–256 a un
sistema Newton di ordine 8. Il massimo fra residui pubblici e gap relativo
è `2.5e-10` per EXP e `2.4e-9` sull'intera matrice. Lo scarto obiettivo
scalato massimo da Clarabel per EXP è `9.5e-9`. Il controllo con 17
coordinate libere usa l'IPM generale e restituisce gli stessi obiettivi e
residui della baseline. Il caso misto a 20 blocchi resta il divario
maggiore nella matrice, con 0.339 ms contro 0.224 ms.
[Derivazione e criteri di accettazione](algorithms/exponential_cone.md#reduced-newton-method-for-fixed-scale-epigraphs)

### Newton ridotto con penalità RQUAD, 2026-11-18

Baseline `a0706e5`, stesso protocollo di due serie da 21 prove. I quattro
casi misti della matrice passano da un KKT di ordine 41–251 a un sistema
Newton di ordine 8. I tempi si riferiscono a questi epigrafi con un solo
RQUAD e con le sue coordinate trasversali libere.

| Blocchi misti | Primal prima (ms) | Primal dopo (ms) | Clarabel (ms) | Passi Newton |
|---:|---:|---:|---:|---:|
| 10 | 0.183 | **0.016** | 0.148 | 4 |
| 20 | 0.330 | **0.018** | 0.209 | 5 |
| 40 | 0.418 | **0.022** | 0.366 | 4 |
| 80 | 0.732 | **0.031** | 0.835 | 4 |

Sui misti della matrice il massimo fra residui pubblici e gap relativo è
`5.6e-16`. Lo scarto obiettivo scalato da Clarabel è al massimo
`1.7e-10`. I tre casi di [regressione con penalità quadratica](README.md#mixed-soc-and-exponential-cones)
sono inclusi nella verifica a `1e-8` con gli obiettivi noti del generatore.
[Derivazione del duale RQUAD](algorithms/exponential_cone.md#adding-a-rotated-quadratic-penalty)

<a name="wide-cone-benchmarks"></a>

### Newton ridotto con più coordinate libere, 2026-11-18

Confronto contro `39ebd1f` su due serie intercalate da 21 prove per
cella, densità dei collegamenti 0.25, una replica. Valori in ms, mediana
delle due mediane. Primal adotta le stesse tolleranze di `1e-8` della
matrice precedente.

| Famiglia | Blocchi × coordinate libere | Primal prima | Primal dopo | Clarabel |
|---|---:|---:|---:|---:|
| EXP | 80 × 24 | 1.588 | **0.060** | 0.919 |
| EXP | 160 × 32 | 3.638 | **0.119** | 2.211 |
| EXP | 240 × 48 | 9.142 | **0.237** | 4.373 |
| Misto | 80 × 24 | 1.947 | **0.056** | 0.935 |
| Misto | 160 × 32 | 5.486 | **0.117** | 2.169 |
| Misto | 240 × 48 | 14.304 | **0.239** | 4.883 |
| Misto | 240 × 64 | 21.301 | **0.334** | 7.264 |

Il test `T315` verifica il passaggio al buffer con dimensione variabile,
il limite a 64 coordinate, il ripiego sull'IPM a 65 coordinate e la
soluzione rispetto a un ottimo analitico.

<a name="sparse-bound-lp"></a>

### LP con bound sparsi, 2026-11-18

Confronto contro `39ebd1f` sui modelli LP del generatore principale. Due
serie intercalate da 21 prove per riga. Per Clarabel 0.11.1 la misura
esclude la costruzione del solver, usa un thread e tolleranze di
`1e-8`. Entrambe le build Primal hanno residui e gap entro `1e-8`.

| Istanza | Primal prima (ms) | Primal dopo (ms) | Clarabel (ms) |
|---|---:|---:|---:|
| lp_50x25 | 0.149 | **0.138** | 0.159 |
| lp_100x50 | 0.640 | **0.578** | 0.644 |
| lp_200x100 | 1.422 | **1.246** | 2.041 |
| lp_400x200 | 6.268 | **5.424** | 10.998 |

Il Newton dell'IPM usa gli elementi CSC delle colonne condivise per
eliminare e recuperare le righe dei bound. Quando gli accoppiamenti
possono essere densi, il solver usa il buffer contiguo. Sul controllo LP
all'80% di densità il residuo massimo rimane `1.01e-9`. In due serie di
conferma da 81 coppie il tempo aumenta dell'1.8–2.0%.

### Verifica dei benchmark SOCP storici, 2026-11-18

Entrambi i comandi documentati in `algorithms/` completano le 31 ripetizioni
e superano i controlli numerici. Il controllo SOCP200 con pesi diversi e
due uguaglianze supera la soglia storica del 5% contro entrambe le baseline.
Il confronto diretto sul caso tra `39ebd1f` e la nuova build dà
0.991 ms e 0.976 ms in 31 coppie alternate.

### Recupero duale SOCP ed epigrafi ruotati con uguaglianze, 2026-11-18

Due serie intercalate da 31 prove, baseline `b5e2029`, Clarabel 0.11.1
a un thread. I tempi in ms sono le mediane delle due mediane.
Il tempo Clarabel include costruzione e solve. Nei casi SOCP200 e
RQUAD200 il numero indica le coordinate di coda, con 100 coni ciascuno.

| Caso | Primal prima | Primal dopo | Clarabel |
|---|---:|---:|---:|
| SOCP200, pesi diversi e due uguaglianze | 0.991 | **0.339** | 0.655 |
| RQUAD40, una somma sulle code | 0.554 | **0.010** | 0.134 |
| RQUAD120, una somma sulle code | 0.396 | **0.022** | 0.341 |
| RQUAD200, una somma sulle code | 0.680 | **0.035** | 0.571 |

Il recupero duale chiude SOCP200 dopo il sesto passo. Il massimo fra
residui pubblici e gap relativo è `1.7e-9` in quel caso, e al massimo
`1.1e-15` nei tre RQUAD. Le soglie del task restano a `1e-8`.
[Recupero duale](algorithms/socp.md)
· [Eliminazione RQUAD](algorithms/socp_fixed_reduction.md#rotated-epigraphs-with-equalities-on-the-tails)

### Baseline della matrice, 2026-11-13

Generatore `bench/pexp_matrix.c`, runner `bench/pexp_matrix.py` (costruisce il
riferimento Clarabel **sulla stessa istanza** e asserisce che gli obiettivi
coincidano; quell'asserzione ha scoperto che il generatore non inizializzava il
seme). Mediane di 5, d=8, rho=0.50, rep=1, una thread, tol 1e-9 su Clarabel.
Tempi in ms; "it" e' il conteggio delle iterazioni, "rotta" la forma del KKT.

| famiglia | blocchi | noi | Clarabel | rapporto | rotta | it |
|---|---:|---:|---:|---:|---|---|
| misto | 10 | 2.20 | 0.12 | 18.7x | denso | 19 |
| misto | 20 | 1.30 | 0.21 | 6.3x | sparso | 25 |
| misto | 40 | 1.57 | 0.38 | 4.1x | sparso | 17 |
| misto | 80 | 2.70 | 0.90 | 3.0x | sparso | 18 |
| solo SOC | 10 | 43.68 | 0.28 | **153.6x** | denso, stalla | 391 |
| solo SOC | 20 | 2.53 | 0.67 | 3.8x | socp | 26 |
| solo SOC | 40 | 5.29 | 1.13 | 4.7x | socp | 30 |
| solo SOC | 80 | 9.44 | 2.84 | 3.3x | socp | 27 |
| solo EXP | 10 | 6.72 | 0.17 | 39.3x | denso | 61 |
| solo EXP | 20 | 12.33 | 0.29 | 43.2x | denso | 49 |
| solo EXP | 40 | 36.73 | 0.35 | **104.8x** | denso | 53 |
| solo EXP | 80 | 657.65 | 0.65 | **1019x** | denso + tagli | 30, 15 round |

Densita' dei link (n=40, d=12): misto 2.11 / 2.31 / 2.86 ms per rho 0.25/0.5/1.0
(Clarabel 0.41 / 0.58 / 0.46) -> 5.1x / 4.0x / 6.3x; solo EXP resta 39-151x,
solo SOC piatto perche' non ha righe (e' il controllo).

Degenerazione per replicazione (n=40): misto 1.53 -> 2.83 -> 5.08 ms con rep
1/2/4 (Clarabel 0.36 -> 0.83 -> 1.44, rapporto stabile 3.4-4.2x); solo EXP
36.9 -> 196.0 -> 94.9 ms (78-306x). La degenerazione costa dimensione, non
iterazioni (misto 17 -> 21 -> 21).

Lettura: il costo per iterazione non e' il collo (0.05-0.35 ms sparso contro
0.9-1.5 denso); lo sono *quale motore parte* e *se il modello entra nella prova
sparsa*. Le tre soglie coinvolte: `order >= 128` (misto, gia' tolta),
`Nsys >= 300 && ncones >= 16` (`primal_conicopt.c`, rotta SOC), `nsoc > 0`
(esclude la classe exp sia dalla prova sparsa sia dalla secante-prima).

### Verifica dopo le modifiche al routing SOC ed EXP

Mediane di 7 con baseline `f97fff2`, patch e Clarabel sullo stesso modello
(`d=8`, `rho=0.50`, `rep=1`). Tempi in ms. Il gap relativo e i residui
pubblici di PRIMAL sono sotto 1e-8 su tutti i casi. Lo scarto obiettivo
relativo massimo rispetto a Clarabel è 2.6e-8.

| Famiglia | Blocchi | PRIMAL prima | PRIMAL dopo | Clarabel |
|---|---:|---:|---:|---:|
| Misto | 10 | 1.030 | 1.036 | 0.174 |
| Misto | 20 | 1.036 | 1.042 | 0.244 |
| Misto | 40 | 1.270 | 1.271 | 0.432 |
| Misto | 80 | 2.289 | 2.273 | 0.960 |
| SOC | 10 | 41.797 | 1.260 | 0.364 |
| SOC | 20 | 2.430 | 2.398 | 0.734 |
| SOC | 40 | 5.112 | 5.017 | 1.230 |
| SOC | 80 | 8.932 | 8.804 | 2.363 |
| EXP | 10 | 3.774 | 1.973 | 0.253 |
| EXP | 20 | 8.062 | 1.509 | 0.345 |
| EXP | 40 | 27.970 | 3.304 | 0.501 |
| EXP | 80 | 666.700 | 6.836 | 0.827 |

EXP80 termina nell'IPM sparso senza tagli. SOC10 termina sul percorso sparso
in 33 iterazioni. L'obiettivo di 2× rispetto a Clarabel resta aperto.

### Arresto del punto interno su EXP puro

Il motore EXP verifica le equazioni, il gap e l'appartenenza ai due coni
prima di proseguire con il polish. Su EXP80 la verifica passa all'iterazione
16, con gap relativo di 3,86e-9 a fronte della tolleranza di 1e-8.

Mediane di 11 prove alternate sullo stesso modello (`d=8`, `rho=0.50`,
`rep=1`). Tempi in ms, baseline `ccb9810`.

| Blocchi EXP | PRIMAL prima | PRIMAL dopo | Clarabel | Rapporto |
|---:|---:|---:|---:|---:|
| 10 | 2.176 | 1.703 | 0.306 | 5.57× |
| 20 | 1.634 | 0.705 | 0.348 | 2.03× |
| 40 | 3.911 | 1.426 | 0.519 | 2.75× |
| 80 | 8.886 | 1.991 | 0.981 | 2.03× |
| 100 | 9.006 | 2.431 | 1.273 | 1.91× |
| 160 | 18.660 | 5.345 | 2.193 | 2.44× |

### Avvio ammissibile per SOC ruotati con un membro fissato

Il solver prova uno slack iniziale scalato sui costi e lo usa solo se
tutti i blocchi sono strettamente ammissibili. Mediane della seconda
serie di 11 prove alternate (`d=8`, `rho=0.50`, `rep=1`). Tempi in ms.

| Blocchi SOC | PRIMAL prima | PRIMAL dopo | Clarabel |
|---:|---:|---:|---:|
| 10 | 1.786 | 0.743 | 0.483 |
| 20 | 3.236 | 1.286 | 1.053 |
| 40 | 7.290 | 1.862 | 1.839 |
| 80 | 12.454 | 5.284 | 3.315 |

Residui pubblici e gap relativo sotto 1e-8 in entrambe le serie.

<a name="istanze-pubbliche"></a>

## 3-quater. Istanze pubbliche

### Stato verificato al 2026-12-05

Primal ha un verdetto verificato per **tutti i 24 casi** che erano
rimasti senza risposta nella rilevazione originale. È il più veloce
tra i riferimenti verificati per ciascuna delle **49 istanze** nella
tabella di confronto. Gli SDP CBLIB inammissibili restituiscono
il verdetto `PRIM_INFEAS`.
La versione 0.1.8 include il solver dell'ultima verifica.

| Famiglia | Casi chiusi | Esito aggiornato |
|---|---|---|
| SDP SDPLIB | `control1`, `theta1`, `mcp100`, `qap5`, `hinf1` | `OPTIMAL` |
| SDP CBLIB | `infeas_clean_10_10_1`, `infeas_clean_10_10_3`, `weak_clean_10_10_3` | `PRIM_INFEAS` |
| Convesso continuo | `PRIMAL1`, `LogExpCR-n20-m400`, `HMCR-n20-m800` | `OPTIMAL` |
| MIPLIB MILP | `p0201`, `gt2`, `pk1` | `INTEGER_OPTIMAL` |
| CBLIB misto-intero conico | `expdesign_D_8_4`, `expdesign_D_12_6`, `expdesign_D_16_8`, `rsyn0805m` | `INTEGER_OPTIMAL` |
| CBLIB SDP misto-intero | `kpart_diw.15.4.29` | `INTEGER_OPTIMAL` |
| CBLIB portafogli misti-interi | `port_12_9_3_a_1`, `port_12_9_3_b_1`, `port_16_12_4_b_1` | `INTEGER_OPTIMAL` |
| CBLIB selezione binaria con PSD | `clsq_random_32_2_a`, `rt_2x4_3bars` | `INTEGER_OPTIMAL` |

[Verifica di `pk1`](#verifica-miplib-pk1-del-2026-12-04) ·
[Verifica di `rsyn0805m`](#verifica-cblib-rsyn0805m-del-2026-12-05) ·
[Confronto EXP e SDP](#verifica-exp-e-sdp-del-2026-11-28) ·
[`qap5`](#verifica-sdplib-qap5-del-2026-11-28) ·
[`truss1`](#verifica-sdplib-truss1-del-2026-11-28) ·
[Verifica dei timeout](#verifica-dei-timeout-pubblici-del-2026-11-26) ·
[Verifiche del 22 novembre](#verifica-mirata-del-2026-11-22) ·
[Verifiche del 23 novembre](#verifica-mirata-del-2026-11-23) ·
[SDPLIB](#verifica-sdplib-del-2026-11-24) ·
[Coni power](#verifica-power-cblib-del-2026-11-24) ·
[`gt2`](#verifica-miplib-gt2-del-2026-11-30) ·
[`p0201`](#verifica-miplib-p0201-del-2026-11-25) ·
[Disegno sperimentale CBLIB](#verifica-cblib-expdesign-del-2026-11-25) ·
[Partizionamento CBLIB](#verifica-cblib-kpart-del-2026-11-25) ·
[Portafogli CBLIB](#verifica-cblib-portafogli-del-2026-11-25)

### Confronto per istanza

Le righe `port_12_*` e `expdesign_D_8_4` riportano
gli esiti, gli obiettivi e i tempi delle verifiche del 25 novembre.
I tempi di `expdesign_D_12_6`, `expdesign_D_16_8`,
`kpart_diw.15.4.29`, `rt_2x4_3bars`, `weak_clean_10_10_3` e
`port_16_12_4_b_1` derivano dal
confronto su formulazioni equivalenti del 4 dicembre.
Per `infeas_clean_10_10_1`, le colonne Primal e Clarabel
riportano i risultati del 25 novembre. Per `hinf1` i tempi
validi derivano dalla verifica del 4 dicembre.
La riga `clsq_random_32_2_a` riporta la verifica del 26 novembre.
Primal, HiGHS e SCIP su `gt2` sono del 30 novembre.
Primal, HiGHS e SCIP su `flugpl` sono del 30 novembre.
La verifica dei timeout
aggiorna i tempi di Primal su otto istanze e i riferimenti indicati nella
relativa sezione. Le colonne Primal e SCIP di `pk1` sono del 4 dicembre.
Le colonne Primal, HiGHS e Pajarito di `rsyn0805m` sono del 5 dicembre.
Le colonne Primal, Clarabel e SCS di `gp_dave_1`, `theta1`, `qap5` e `truss1`
sono del 28 novembre. Primal, Clarabel e Hypatia su `control1` sono del
29 novembre.
Per `CVXQP1_S`, `PRIMAL1`, `DUAL1`, `HS118`, `HS21` e `QAFIRO`,
i tempi di Primal, HiGHS, Clarabel e SCS sono del 29 novembre.
Le colonne Primal, HiGHS, Clarabel e SCS dei sei LP Netlib sono del
2 dicembre. Primal e Clarabel su `infeas_clean_10_10_3` sono del
28 novembre.
La riga `ex1223a` usa il confronto ripetuto riportato
più sotto. Le colonne Primal e Clarabel di `beck751` e `rijc781`
sono del 28 novembre. Il confronto tra Primal, Clarabel e SCS
su `HMCR-n20-m400` è del 24 novembre. Il tempo SCS di `mcp100` e quello HiGHS di
`p0201` provengono dalle rispettive verifiche ripetute.
Primal, Clarabel e SCS su `demb761` sono del 29 novembre.
Primal e Pajarito sui design A ed E sono del 29 novembre.
Le altre misure risalgono al 19 novembre.
Il trattino nella colonna Pajarito indica che manca un tempo valido per lo stesso ottimo.
[Disegno sperimentale](#verifica-cblib-expdesign-del-2026-11-25) ·
[Partizionamento](#verifica-cblib-kpart-del-2026-11-25) ·
[Portafogli](#verifica-cblib-portafogli-del-2026-11-25) ·
[Inammissibilità SDP](#inammissibilità-sdp-cblib) ·
[Certificato esatto CBLIB](#verifica-cblib-infeas_clean_10_10_3-del-2026-11-28) ·
[Netlib afiro](#verifica-netlib-afiro-del-2026-11-28) ·
[SDPLIB control1 e hinf1](#verifica-sdplib-control1-e-hinf1-del-2026-11-25) ·
[Nuovo confronto control1](#verifica-sdplib-control1-del-2026-11-29) ·
[PRIMAL1 e DUAL1](#verifica-primal1-e-dual1-del-2026-11-29) ·
[HS118 e HS21](#verifica-hs118-del-2026-11-29) ·
[`CVXQP1_S`](#verifica-cvxqp1_s-del-2026-11-29) ·
[Selezione binaria con PSD](#verifica-cblib-selezione-binaria-con-psd-del-2026-11-26)

49 istanze da cinque set pubblici, scaricate da `bench/fetch_instances.py`
(harness della **PR #32**, usata in prestito e **non** mergiata): CBLIB 27
(SOC/exp/pow/PSD, con e senza interi), SDPLIB 6 (SDP puro), Maros-Meszaros 6
(QP convesso), Netlib 6 (LP), MIPLIB 2017 4 (MILP). La rilevazione originale
usa un run per cella con tetto **60 s**. Le celle Pajarito/Hypatia vengono
da un processo Julia con run caldo
(il tempo è della solve, non della compilazione).

I lettori sono quelli corretti in `9933143` (T277/T278): le righe MPS di questo
set, misurate prima di quella correzione, erano un **rilassamento** (il marker
`MARK0000 'MARKER' 'INTORG'` letto come colonna). Le colonne di riferimento sono
Python (`highspy`, `clarabel` 0.11.1, `scs` 3.3.1, `pyscipopt`) tranne
Pajarito/Hypatia, che girano in Julia 1.13.2 con Hypatia 0.11.0 e Pajarito 0.8.3
(subsolver: HiGHS 1.26.0 per l'OA, Clarabel 0.11.1 senza decomposizione cordale).

| instance | set | class | vars x cons | Primal (s) | HiGHS (s) | Clarabel (s) | SCS (s) | SCIP (s) | Pajarito/Hypatia/other (s) | obj |
|---|---|---|---|---|---|---|---|---|---|---|
| port_12_9_3_a_1 | cblib | soc+exp+psd+int | 90 x 169 | **0.004568** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 17.246444 | -0.0332185523 |
| port_12_9_3_b_1 | cblib | soc+exp+psd+int | 91 x 170 | **0.003490** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 6.600786 | -0.0347049507 |
| port_16_12_4_b_1 | cblib | soc+exp+psd+int | 120 x 232 | **0.086281** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 12.288385 (Clarabel + SLSQP per blocchi) | -0.0440155425 |
| expdesign_D_8_4 | cblib | exp+psd+int | 61 x 148 | **0.000938** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 0.045817 | 0.8433069245 |
| expdesign_D_12_6 | cblib | exp+psd+int | 127 x 311 | **0.000454** (`INTEGER_OPTIMAL`) | 1.262046 (log-det OA) | N/A | N/A | N/A | 0.009727 (SLSQP + B&B) | -0.5202490151 |
| expdesign_D_16_8 | cblib | exp+psd+int | 217 x 534 | **0.002083** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 0.041816 (SLSQP + B&B) | 2.9313367330 |
| kpart_diw.15.4.29 | cblib | psd+int | 105 x 255 | **0.002577** (`INTEGER_OPTIMAL`) | 0.632855 (set partitioning) | N/A | N/A | N/A | — | -95 |
| rt_2x4_3bars | cblib | psd+int | 64 x 190 | **0.028783** (`INTEGER_OPTIMAL`) | 12.899421 (tagli PSD) | N/A | N/A | N/A | — | 3.0811388301 |
| clsq_random_32_2_a | cblib | psd+int | 33 x 979 | **0.002406** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 11.626202 | 7.1485454105 |
| expdesign_A_8_4 | cblib | psd+int | 29 x 134 | **0.001177** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 0.028824 | 5.9368222120 |
| expdesign_E_8_4 | cblib | psd+int | 26 x 50 | **0.000685** (`INTEGER_OPTIMAL`) | N/A | N/A | N/A | N/A | 0.016068 | -0.3440454473 |
| syn05m | cblib | exp+int | 24 x 65 | **0.002208** | N/A | N/A | N/A | N/A | 0.059736 | -837.732400898 |
| syn10m | cblib | exp+int | 42 x 120 | **0.023883** | N/A | N/A | N/A | N/A | 0.034542 | -1267.353550002 |
| rsyn0805m | cblib | exp+int | 174 x 537 | **0.255289** (`INTEGER_OPTIMAL`) | 0.648245 (OA) | N/A | N/A | N/A | 1.913588 (Pajarito) | -1296.12060292 |
| batchdes | cblib | exp+int | 25 x 73 | **0.000368** | N/A | N/A | N/A | N/A | 0.024116 | 167427.6571147 |
| ex1223a | cblib | exp+int | 17 x 60 | **0.0110** | N/A | N/A | N/A | N/A | 0.0167 | 4.57958 |
| synthes2 | cblib | exp+int | 16 x 47 | **0.003786** | N/A | N/A | N/A | N/A | 0.045426 | 73.035312274 |
| beck751 | cblib | exp | 80 x 59 | **0.000040** | N/A | 0.000347 | 0.0012 | N/A | 0.0038 | 7.50095 |
| demb761 | cblib | exp | 131 x 93 | **0.000076** (`OPTIMAL`) | N/A | 0.000639 | 0.618028 ✗ | N/A | 0.0043 | 22.310862853 |
| rijc781 | cblib | exp | 24 x 17 | **0.000027** | N/A | 0.000072 | 0.0002 | N/A | 0.0012 | -4.41429 |
| gp_dave_1 | cblib | exp | 705 x 988 | **0.001684** | N/A | 0.006903 | 0.097024 | N/A | 0.2190 | 5.5065265164 |
| LogExpCR-n20-m400 | cblib | exp | 2022 x 1603 | **0.003069** | N/A | 0.020650 | 0.030101 | N/A | 2.6629 | 0.0164814 |
| HMCR-n20-m400 | cblib | pow | 2022 x 1603 | **0.002946** | N/A | 0.015535 | 0.052495 | N/A | 2.5334 | 0.0345743 |
| HMCR-n20-m800 | cblib | pow | 4022 x 3203 | **0.005792** | N/A | fail | 0.104136 | N/A | 10.0290 | 0.0390837 |
| infeas_clean_10_10_1 | cblib | sdp-infeas | 55 x 10 | **0.000010** (`PRIM_INFEAS`) | N/A | 0.003661 (`PrimalInfeasible`) | >60s | N/A | fail (SLOW_PROGRESS) | infeasible |
| infeas_clean_10_10_3 | cblib | sdp-infeas | 55 x 10 | **0.000010** (`PRIM_INFEAS`) | N/A | 0.003182 (`AlmostPrimalInfeasible`, certificato verificato) | 5.4682 | N/A | fail (SLOW_PROGRESS) | infeasible |
| weak_clean_10_10_3 | cblib | sdp-infeas | 55 x 10 | **0.0000085** (`PRIM_INFEAS`) | N/A | 0.000950 (riduzione facciale) | >60s | N/A | fail (SLOW_PROGRESS) | infeasible |
| control1 | sdplib | sdp | 21 x 70 | **0.003227** (`OPTIMAL`) | N/A | 0.003395 | >60s | N/A | 0.001447 ✗ (Hypatia) | 17.7846267648 |
| hinf1 | sdplib | sdp | 13 x 41 | **0.002085** (`OPTIMAL`) | N/A | 0.005626 (rifinitura QR) | 0.1340 ✗ | N/A | 0.0029 ✗ | 2.0326007779 |
| theta1 | sdplib | sdp | 104 x 1275 | **0.001077** | N/A | 0.507051 ✗ | 0.043496 | N/A | 0.2877 | 23 |
| truss1 | sdplib | sdp | 6 x 19 | **0.000029** | N/A | 0.000132 | 0.000286 | N/A | 0.0026 | -8.9999963153 |
| qap5 | sdplib | sdp | 136 x 351 | **0.001577** | N/A | 0.023732 | 0.012461 | N/A | 0.0389 | -436 |
| mcp100 | sdplib | sdp | 100 x 5050 | **0.058056** | N/A | 0.16674 | 0.851940 | N/A | 0.5324 | 226.157 |
| HS21 | maros-meszaros | qp | 2 x 1 | **0.0000115** (`OPTIMAL`) | 0.000159 ✗ | 0.00002075 | 0.00005025 | 0.0073 | 0.0019 | 0.04 |
| HS118 | maros-meszaros | qp | 15 x 17 | **0.000032** (`OPTIMAL`) | 0.000237 ✗ | 0.000078 | 0.000162 | 0.0094 | 0.0026 | 664.82045 |
| QAFIRO | maros-meszaros | qp | 32 x 27 | **0.000106** (`OPTIMAL`) | 0.000339 ✗ | 0.000135 | 0.000141 | 0.0042 | 0.0028 | -1.5907817939 |
| DUAL1 | maros-meszaros | qp | 85 x 1 | **0.000259** (`OPTIMAL`) | 0.001060 | 0.001791 | 0.000754 | 0.0784 | 0.0116 | 0.0350129657 |
| PRIMAL1 | maros-meszaros | qp | 325 x 85 | **0.000311** (`OPTIMAL`) | 0.011438 | 0.002608 | 0.001170 | 0.9942 | 0.1304 | -0.0350129657 |
| CVXQP1_S | maros-meszaros | qp | 100 x 50 | **0.000433** (`OPTIMAL`) | 0.000863 ✗ | 0.000456 | 0.001229 | 0.1125 | N/A | 11590.71812305 |
| afiro | netlib | lp | 32 x 27 | **0.0000725** | 0.000234 | 0.000091 | 0.000268 | 0.000334 | 0.0018 | -464.75314286 |
| adlittle | netlib | lp | 97 x 56 | **0.0003695** | 0.000645 | 0.000395 | 0.001818 ✗ | 0.0018 | 0.0070 | 225494.96319 |
| blend | netlib | lp | 83 x 74 | **0.000393** | 0.000726 | 0.000405 | 0.001128 ✗ | 0.0017 | 0.0029 | -30.81214985 |
| sc50a | netlib | lp | 48 x 50 | **0.000131** | 0.000300 | 0.000177 | 0.000749 ✗ | 0.0005 | 0.0016 | -64.57507706 |
| share2b | netlib | lp | 79 x 96 | **0.000508** | 0.000826 | 0.000520 | 0.002163 ✗ | 0.0021 | 0.0048 | -415.73224068 |
| stocfor1 | netlib | lp | 111 x 117 | **0.000352** | 0.000639 | 0.000617 | 0.004191 ✗ | 0.0014 | 0.0045 | -41131.97621944 |
| flugpl | miplib | milp | 18 x 18 | **0.000073** (`INTEGER_OPTIMAL`) | 0.039647 | N/A | N/A | 0.005898 | 0.0872 | 1201500 |
| p0201 | miplib | milp | 201 x 133 | **0.004542** | 0.514129 | N/A | N/A | 0.297278 | 0.5229 | 7615 |
| gt2 | miplib | milp | 188 x 29 | **0.009337** (`INTEGER_OPTIMAL`) | 0.025642 | N/A | N/A | 0.015613 | 0.0400 | 21166 |
| pk1 | miplib | milp | 86 x 45 | **23.608** | >60s | N/A | N/A | 60.814 | >60s | 11 |

**Note misurate** (le celle con ✗ indicano un risultato del riferimento
fuori dal criterio comune di accuratezza; `N/A` nella colonna SCIP sulle righe CBF
significa **non misurato**: `bench/scip_cbf.c` richiede le librerie di sviluppo
di SCIP, che su questa macchina non ci sono — i wheel di `pyscipopt` non le
portano. Su MPS e MILP SCIP c'è):

- `expdesign_D_12_6`: nella rilevazione originale Pajarito chiude a
  `-0.437`. Il riferimento `-0.520253` era stato controllato con una
  tolleranza esponenziale di `5e-6`. La verifica successiva certifica il
  valore `-0.5202490151` a `1e-8`.
- `hinf1`: SCS `2.0339587` e Pajarito `2.0326681` contro il `2.0326` di
  SDPLIB. Nella verifica del 25 novembre Clarabel restituisce
  `AlmostSolved` a `2.0326400951`, con scarto obiettivo scalato
  `7.76e-6` rispetto alla soluzione di Primal.
- **Nel confronto del 19 novembre Primal si ferma senza soluzione o senza certificato** sui casi SDP
  costruiti come inammissibili (`infeas_clean_*`, `weak_clean_*`), sui cinque
  SDP puri `control1`, `hinf1`, `theta1`, `qap5`, `mcp100`, sul QP `PRIMAL1`
  e su vari modelli misto-interi conici.
  Le verifiche del 22 e 23 novembre riportano i risultati successivi per
  `PRIMAL1`, `LogExpCR-n20-m400`, `control1`, `theta1` e i tre SDP CBLIB
  inammissibili.

### Verifica dei timeout pubblici del 2026-11-26

Misure sui CBF e MPS originali a un thread, build `-O2`. I tempi di
Primal coprono `PRIMAL_optimize`, senza lettura del modello. Sulle
istanze già risolte dalla revisione `210a929` si riporta la mediana di
tre misure dopo il riscaldamento. Su `LogExpCR-n20-m400` si riportano
le mediane di 11 prove intercalate dopo il riscaldamento, senza lettura
né costruzione del modello per tutti e tre i solver.

| Istanza | Primal a `210a929` (s) | Primal verificato (s) | Obiettivo | Massimo residuo | Gap relativo |
|---|---:|---:|---:|---:|---:|
| LogExpCR-n20-m400 | 2.571418 | **0.003069** | 0.01648143805 | 4.62e-14 | 5.38e-9 |
| HMCR-n20-m800 | 0.005792 | 0.005792 | 0.03908368729 | 2.49e-14 | 2.75e-11 |
| theta1 | 4.760287 | 4.760287 | 23.0000000087 | 3.34e-9 | 2.06e-9 |
| qap5 | 0.237235 | 0.237235 | −435.999999 | 5.12e-11 | 3.01e-9 |
| mcp100 | 0.058056 | 0.058056 | 226.15735152 | 2.22e-16 | 1.51e-9 |
| p0201 | 0.004542 | 0.004542 | 7615 | 0 | 0 |

Sul CBF `LogExpCR-n20-m400`, Clarabel 0.11.1 impiega 0.020650 s e
SCS 3.3.1 impiega 0.030101 s. Il controllo sui dati originali verifica
ammissibilità primale e duale, stazionarietà e gap relativo entro
`1e-8`. Lo scarto massimo tra gli obiettivi dei tre solver è inferiore
a `5e-9`. [Derivazione del Newton ridotto](algorithms/exponential_cone.md#reducing-a-log-sum-exp-of-hinged-losses)

La colonna SCS di `HMCR-n20-m800` e la colonna Clarabel di `mcp100`
riusano i confronti ripetuti del 24 novembre. La colonna SCIP di
`p0201` riusa il confronto del 25 novembre. I riferimenti per
`theta1` e `qap5` di quella verifica sono quelli del 19 novembre.

Queste due misure storiche sono superate dalle verifiche di
[`rsyn0805m` del 5 dicembre](#verifica-cblib-rsyn0805m-del-2026-12-05) e
[`pk1` del 4 dicembre](#verifica-miplib-pk1-del-2026-12-04).

| Istanza | Tempo (s) | Esito | Obiettivo ammissibile | Violazione massima | Riferimento |
|---|---:|---|---:|---:|---:|
| rsyn0805m | 61.463 | TIME_LIMIT | −1069.2459830048 | 1.78e-15 | −1296.12 |
| pk1 | 60.425 | TIME_LIMIT | 12 | 0 | 11 |

Il limite interno di 60 s viene controllato durante la ricerca. Il
tempo totale include il completamento dell'ultimo passo e la
pubblicazione dell'incumbent. I due punti sono interi e ammissibili,
con stato `PRIM_FEAS`.

### Verifica MIPLIB pk1 del 2026-12-04

Due serie da due solve intercalati sul MPS originale a un thread,
con lettura esclusa. Le tolleranze di ammissibilità e interezza
sono `1e-8`. SCIP 10.0.2 usa gap zero. Il limite di tempo del
riferimento è salito a 90 s dopo un arresto a 60 s. Primal ha
usato 60 s e il limite predefinito di 100.000 nodi.

| Solver | Prima serie (s) | Seconda serie (s) | Obiettivo | Limite | Massimo residuo |
|---|---:|---:|---:|---:|---:|
| Primal | **23.557** | **23.659** | 11 | 11 | 0 |
| SCIP | 61.893 | 59.735 | 11 | 11 | 0 |

Primal trova l'incumbent e prova l'inammissibilità del raggio 10
per tutte le cardinalità possibili. Il controllo indipendente
ricalcola obiettivo, bound, righe e interezza dalle colonne MPS
originali. Il tempo SCIP di 52.768 s del confronto precedente
rimane riportato sotto.
[Ricerca e prova minimax](algorithms/mixed_integer_optimization.md#binary-minimax-search-and-cutoff-proof)

### Verifica di pk1 del 2026-11-27

MPS originale, un thread, build `-O2`. Le prove Primal usano
ammissibilità, interezza e gap relativo a `1e-8`. La sonda a 5 s
intercala la stessa build con la ricerca minimax attiva e disattivata.
Il tempo al punto iniziale include la preparazione della radice.

| Configurazione | Limite (s) | Esito | Incumbent | Tempo al punto iniziale (s) | Tempo solve (s) |
|---|---:|---|---:|---:|---:|
| Primal, ricerca disattivata | 5 | TIME_LIMIT | 15 | — | 5.073 |
| Primal, ricerca minimax | 5 | TIME_LIMIT, 2/2 run | 11 | 1.671–1.716 | 5.070–5.098 |
| Primal, ricerca minimax | 60 | TIME_LIMIT | 11 | 1.788 | 62.292 |
| SCIP 10.0.2 | 60 | OPTIMAL | 11 | — | 52.768 |

Il ricalcolo indipendente sul MPS conferma zero violazioni di righe,
bound e interezza per i punti di Primal. SCIP usa ammissibilità a
`1e-8` e gap obiettivo zero e chiude con limite globale 11 dopo
342588 nodi. A 60 s Primal consegna l'incumbent con stato `PRIM_FEAS`.
[Ricerca minimax](algorithms/mixed_integer_optimization.md#binary-minimax-search-and-cutoff-proof)

### Verifica EXP e SDP del 2026-11-28

Mediane di 11 solve intercalate a un thread dopo il riscaldamento.
Build Primal `-O2`. I tempi coprono `PRIMAL_optimize` e `solve()`.
Tutti i tempi escludono la lettura e la costruzione del modello.
Le verifiche al valore `1e-8` ricalcolano obiettivo, ammissibilità
primale e duale, stazionarietà e gap dai coefficienti originali.

| Istanza | Primal (ms) | Clarabel 0.11.1 (ms) | SCS 3.3.1 (ms) | Obiettivo | Massimo residuo Primal | Gap relativo Primal |
|---|---:|---:|---:|---:|---:|---:|
| `gp_dave_1` | **1.684** | 6.903 | 97.024 | 5.5065265164 | 7.94e-11 | 2.36e-11 |
| `theta1` | **1.077** | 507.051 ✗ | 43.496 | 23 | 3.85e-14 | 1.29e-15 |

Sul CBF `gp_dave_1`, 151 epigrafi esponenziali diventano 16
log-sum-exp su 101 coordinate. Il sistema Newton conserva 519
disuguaglianze affini. La build precedente ha impiegato 39.506 s
con trace e ha restituito una violazione conica di `1.78e-8`.
Nella serie aggiornata lo scarto massimo tra gli obiettivi è `8.77e-9`
e tutti e tre i solver superano la verifica originale.
[Derivazione e implementazione](algorithms/exponential_cone.md#reducing-grouped-exponential-epigraphs)

Su `theta1`, il controllo basato su SDPA ricostruisce i due blocchi
PSD dai coefficienti originali e verifica il certificato di valore 23.
La mediana precedente di Primal era 4.760 s. Il residuo massimo
di SCS è `5.65e-10`, quello di Clarabel è `3.40e-8`. SCS usa
tolleranze interne `1e-9` e Clarabel `1e-8` in entrambe le tabelle.
[Certificato a clique](algorithms/semidefinite_programming.md#clique-certificates-for-graph-theta-problems)

La verifica A/B delle rotte esponenziali esistenti, con 41 prove
alternate dopo il riscaldamento, ha misurato `beck751` da 35 a 41 µs,
`rijc781` da 24 a 29 µs e `LogExpCR-n20-m400` da 3.042 a 3.066 ms,
con tutti i residui e i gap entro `1e-8`. In una serie separata di 41
prove intercalate, Primal e Clarabel hanno mediane di 40 e 347 µs su
`beck751`, e 27 e 72 µs su `rijc781`. Sul secondo caso Clarabel usa
`1e-10` per rispettare il criterio originale. In entrambe le prove,
i residui massimi, i gap e gli scarti scalati dell'obiettivo sono entro
`1e-8` per entrambi i solver.

### Verifica SDPLIB qap5 del 2026-11-28

Il CBF di `qap5` deriva dallo SDPA originale. Primal trova un
certificato duale di rango uno di valore `-436`. Ricostruisce il
blocco primale con proiezioni sullo spazio affine e sul cono PSD
con lo stesso nucleo. Il ricalcolo indipendente sullo SDPA verifica
entrambi i blocchi, la stazionarietà e il gap a `1e-8`.
[Derivazione](algorithms/semidefinite_programming.md#rank-one-certificates-for-binary-moment-sdps)

| Solver | Mediana (ms) | Massimo residuo | Gap relativo |
|---|---:|---:|---:|
| Primal `-O2` | **1.577** | 1.14e-13 | 1.05e-15 |
| Clarabel 0.11.1 | 23.732 | 3.32e-10 | 7.15e-13 |
| SCS 3.3.1 | 12.461 | 4.36e-10 | 8.35e-13 |

Mediane di 11 prove intercalate, a un thread, dopo il riscaldamento.
Tutti dichiarano l'ottimo e concordano con il riferimento `-436`.
I tempi coprono `PRIMAL_optimize` e `solve()`, esclusa la costruzione.
Primal usa `1e-8` con fattore near-optimal pari a 1. Clarabel usa
`1e-10` e SCS `1e-9` internamente per superare il controllo sullo SDPA.
La mediana precedente di Primal era 237.235 ms.

### Verifica SDPLIB truss1 del 2026-11-28

I sei blocchi PSD 2×2 di `truss1` condividono le due diagonali.
Il blocco scalare limita una diagonale a 1. Primal risolve un LP
al raggio unitario, riscalando poi la soluzione e i moltiplicatori
per ottenere il punto e i sette blocchi duali originali.
[Derivazione](algorithms/semidefinite_programming.md#shared-diagonals-in-2-by-2-psd-blocks)

| Solver | Mediana (µs) | Massimo residuo | Gap relativo |
|---|---:|---:|---:|
| Primal `0dfa381` | 334.0 | 1.78e-15 | 6.35e-9 |
| Primal con riduzione | **29.0** | 7.78e-16 | 9.35e-17 |
| Clarabel 0.11.1 | 132.5 | 1.13e-9 | 3.09e-11 |
| SCS 3.3.1 | 286.2 | 9.77e-13 | 1.01e-14 |

Mediane di 21 solve intercalate dopo il riscaldamento, build Primal
`-O2`, un thread, lettura e costruzione escluse. Le tolleranze interne
sono `1e-8` per Primal con fattore near-optimal pari a 1, `1e-10` per
Clarabel e `1e-9` per SCS. Il controllo indipendente sui dati SDPA
verifica stazionarietà, PSD primale e duale e gap entro `1e-8`.
Il valore certificato è `-8.99999631528689`.

### Verifica mirata del 2026-11-22

Queste prove aggiornano i singoli casi indicati nella fotografia del 19 novembre.

Sul QP pubblico `PRIMAL1`, il passo finale a regolarizzazione adattiva
risolve il caso che nella tabella del 19 novembre era fermo a `rc=1007`.
Due serie da 21 solve alternate fra la base `cf8a3c8` e la build modificata,
con Clarabel 0.11.1 a un thread. Tutti i tempi escludono lettura, conversione
e costruzione del solver di riferimento. Le tolleranze restano `1e-8`.

| Istanza | Primal prima (ms) | Primal dopo (ms) | Clarabel (ms) |
|---|---:|---:|---:|
| `PRIMAL1` | `rc=1007` in 42/42 | 8.653 / 8.655 | 2.619 / 2.582 |

La build modificata restituisce `OPTIMAL` in 42/42 solve, obiettivo
`-0.03501296573288044`, violazione pubblica massima `3.43e-10` e gap relativo
`1.98e-11`. Lo scarto di obiettivo rispetto a Clarabel, scalato per
`1 + abs(obj_ref)`, è `5.59e-10`. I QP di controllo `DUAL1` e `CVXQP1_S`
mantengono stato e obiettivo e cambiano al massimo dello 0,4% nelle mediane.
Il confronto usa gli stessi dati Maros–Meszaros della tabella storica.

Sul CBLIB `LogExpCR-n20-m400`, il correttore nativo a complementarità zero
chiude entro le tolleranze prima del fallback a tagli. Mediana di tre solve
senza debug, con lo stesso criterio di misura e tolleranze.

| Istanza | Primal prima (s) | Primal dopo (s) | Clarabel (s) |
|---|---:|---:|---:|
| `LogExpCR-n20-m400` | >60 | 2.423 | 0.02027 |

Primal restituisce `OPTIMAL` in 3/3 solve, obiettivo `0.016481437317`, gap
relativo `2.60e-9` e violazione pubblica massima `4.76e-13`. L'obiettivo di
Clarabel è `0.016481441943` e lo scarto scalato è `4.55e-9`.

Su `gp_dave_1`, il ripristino dei moltiplicatori delle righe originali
riduce il residuo di stazionarietà pubblicato da `3.312` a `1.70e-10`.
L'obiettivo primale e il gap relativo rimangono rispettivamente
`5.506526406863336` e `5.92e-10` nella verifica fra le due build.

### Verifica CVXQP1_S del 2026-11-29

La forma standard compatta rimuove 50 colonne vuote. La condensazione
di 100 scarti privati e dei relativi moltiplicatori riduce il KKT da
350 a 150 righe e colonne. La stessa analisi simbolica serve anche
per il punto iniziale.
[Derivazione della condensazione](algorithms/quadratic_programming.md#compacting-bounds-and-reusing-the-pattern-at-startup)

| Solver | Serie 1 (ms) | Serie 2 (ms) | Mediana delle serie (ms) | Obiettivo | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|---:|---:|
| Primal `351d93e` | 0,622 | 0,564 | 0,593 | 11590.71811977427 | 3.06e-10 | 8.84e-11 |
| Primal | **0,434** | **0,432** | **0,433** | 11590.71812305383 | 6.94e-10 | 4.47e-10 |
| Clarabel 0.11.1 | 0,454 | 0,457 | 0,456 | 11590.71812054497 | 1.08e-12 | 1.43e-10 |
| SCS 3.3.1 | 1,271 | 1,186 | 1,229 | 11590.71811942696 | 6.81e-10 | 2.65e-14 |
| HiGHS 1.15.1 | 0,911 ✗ | 0,815 ✗ | 0,863 ✗ | 11590.71811942677 | 1.32e-7 | 2.29e-10 |

Due serie da 21 prove intercalate, a un thread e dopo il riscaldamento.
I tempi di Primal (`-O2`) coprono `PRIMAL_optimize`. Quelli dei
riferimenti escludono caricamento e costruzione. Il controllo indipendente
usa le matrici MAT originali e richiede residui, gap e scarto obiettivo
entro `1e-8`. Lo scarto obiettivo scalato fra Primal e Clarabel è
`2.16e-10`. Il tempo HiGHS è fuori criterio per la stazionarietà e
quello di SCIP nella tabella principale risale al 19 novembre.

### Verifica CVXQP1_S del 2026-11-28

Il QP Maros–Mészáros ha 100 variabili, 50 uguaglianze, 672 elementi
non nulli nella Hessiana simmetrica e 148 nella matrice delle uguaglianze.
Il percorso diretto fattorizza il KKT aumentato sparso e riusa lo stesso
fattore numerico per predittore e correttore.
[Equazioni e politica di ripiego](algorithms/quadratic_programming.md#direct-factorization-of-the-sparse-kkt-system)

| Solver | Mediana (ms) | Obiettivo | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|
| Primal `724c070` | 10.175 | 11590.71811977427 | 3.06e-10 | 8.84e-11 |
| Primal | 0.572 | 11590.71811977427 | 3.06e-10 | 8.84e-11 |
| Clarabel 0.11.1 | **0.463** | 11590.71812054497 | 1.08e-12 | 1.43e-10 |
| SCS 3.3.1 | 1.187 | 11590.71811942696 | 6.81e-10 | 2.65e-14 |
| HiGHS 1.15.1 | 0.834 ✗ | 11590.71811942677 | 1.32e-7 | 2.29e-10 |

Mediane di 21 solve intercalati a un thread dopo il riscaldamento.
Primal (`-O2`), Clarabel e SCS usano tolleranze `1e-8`. HiGHS usa
`1e-8` per ammissibilità primale e duale. Per ogni prova, il controllo
indipendente usa le matrici del file MAT originale per ricalcolare
obiettivo, violazione delle righe e dei bound, stazionarietà e gap.
Il tempo HiGHS è fuori dal criterio comune `1e-8` sulla stazionarietà
in unità originali. I tempi escludono lettura e costruzione del solver
di riferimento. La misura SCIP nella tabella principale risale al 19 novembre.

### Verifica HS118 del 2026-11-29

Il working set duale risolve i QP con Hessiana diagonale e lati
lineari finiti. Se una riga entrante è dipendente dalle righe attive,
scambia le righe lungo una direzione nulla del Gram.
[Derivazione](algorithms/quadratic_programming.md#diagonal-qps-with-inequalities-and-bounds)

| Istanza | Primal `c1575c4` (µs) | Primal (µs) | Clarabel 0.11.1 (µs) | SCS 3.3.1 (µs) | HiGHS 1.15.1 (µs) | Obiettivo Primal |
|---|---:|---:|---:|---:|---:|---:|
| `HS118` | 296,5 | **32,0** | 77,9 | 161,5 | 237,4 ✗ | 664.8204500000427 |
| `HS21` | 28,5 ✗ | **11,5** | 20,75 | 50,25 | 159,3 ✗ | 0.04 |
| `QAFIRO` | 590 | 579 | **136** | 141 | 327 ✗ | -1.590781793906496 |

Due serie da 21 prove intercalate a un thread sui MAT originali.
`QAFIRO` è un controllo con una serie da 21 prove. I tempi escludono
lettura e costruzione. Primal è compilato con `-O2`. La verifica
indipendente richiede residui, gap e scarto obiettivo entro `1e-8`.
Clarabel usa tolleranze interne `1e-9` su `HS21` e `HS118` e
`1e-8` su `QAFIRO`. I residui e i gap HiGHS superano il criterio
comune.

Su `HS118` il residuo massimo di Primal è `3.67e-12` e il gap
è `3.21e-14`. Su `HS21` entrambi sono zero ai decimali misurati.
La vecchia build riportava `OPTIMAL` su `HS21` con obiettivo
`0.0400007358307126` e gap `1.99e-6`. La nuova misura sostituisce
il confronto precedente. La formula del termine lineare del duale
diagonale è stata corretta per costi non nulli nelle variabili
eliminate. `PRIMAL1` e `DUAL1` mantengono la vittoria e la qualità
nel ricontrollo.

### Verifica PRIMAL1 e DUAL1 del 2026-11-29

In `PRIMAL1`, l'eliminazione delle 324 variabili libere con Hessiana
diagonale lascia un QP sul simplesso per gli 85 moltiplicatori delle righe.
`DUAL1` ha direttamente questa forma. Il metodo a insieme di lavoro
estende la Cholesky all'ingresso di una coordinata e ricostruisce le
soluzioni nei due modelli originali.
[Derivazione del metodo](algorithms/quadratic_programming.md#working-sets-for-qps-on-a-simplex)

| Istanza | Primal `7518acc` (ms) | Primal (ms) | SCS 3.3.1 (ms) | Clarabel 0.11.1 (ms) | HiGHS 1.15.1 (ms) | Obiettivo Primal |
|---|---:|---:|---:|---:|---:|---:|
| `PRIMAL1` | 8,782 | **0,311** | 1,170 | 2,608 | 11,438 | -0.03501296573347711 |
| `DUAL1` | 2,107 | **0,259** | 0,754 | 1,791 | 1,060 | 0.03501296573346869 |

Mediane di due serie da 21 prove intercalate a un thread dopo il
riscaldamento. Le mediane Primal per serie sono 0,314 e 0,308 ms su
`PRIMAL1`, 0,258 e 0,260 ms su `DUAL1`. Le corrispondenti mediane
SCS sono 1,158 e 1,182 ms, 0,765 e 0,743 ms. I tempi escludono
lettura dei file e costruzione dei solver di riferimento. Primal è
compilato con `-O2` e confrontato a `1e-8` sui file MAT originali.
I residui originali massimi di Primal sono `1.71e-14` e `1.85e-14`,
con gap relativi `4.54e-17` e `2.14e-16`. Tutti e quattro i solver
rispettano il criterio comune a `1e-8`. Le misure SCIP e Pajarito
nella tabella principale risalgono alla rilevazione precedente.

### Verifica PRIMAL1 del 2026-11-26

Il QP Maros–Meszaros restituisce `OPTIMAL` con Primal `1d5ce18`
in tutte le 21 prove misurate. Il lettore MPS riceve gli stessi
coefficienti del file `.mat` originale usato per i due riferimenti.

| Solver | Mediana (ms) | Obiettivo | Massimo residuo | Gap relativo |
|---|---:|---:|---:|---:|
| Primal `-O2` | 8.826 | -0.035012965733 | 3.43e-10 | 1.98e-11 |
| Clarabel 0.11.1 | 2.543 | -0.035012965154 | 2.22e-11 | 1.14e-9 |
| SCS 3.3.1 | **1.159** | -0.035012965698 | 5.26e-10 | 4.03e-11 |

Mediane di 21 prove intercalate a un thread dopo il riscaldamento.
Tolleranze `1e-8` per tutti e tre i solver. I tempi escludono lettura,
conversione e costruzione dei solver di riferimento. Obiettivo,
fattibilità e stazionarietà sono ricalcolati dai dati Maros–Meszaros.
Lo scarto scalato fra gli obiettivi è al più `5.59e-10`.

### Verifica mirata del 2026-11-23

Su `control1` (SDPLIB), la base `c52903d` termina con `rc=1007` dopo 23.72 s.
Con l'equilibratura per congruenza delle LMI affini il modello originale
raggiunge `OPTIMAL` in 7 solve su 7. Mediana **60.44 ms**, un thread e sola
chiamata di solve. Obiettivo primale `17.78462672722526`,
coerente con `17.78463` alla precisione pubblicata da SDPLIB. Il gap relativo
è `8.74e-10` e la massima violazione pubblica è `3.56e-15`, con tolleranze
`1e-8`. Le misure si riferiscono al punto ricostruito nelle unità originali.
[Equilibratura e verifica](algorithms/semidefinite_programming.md#equilibrating-an-affine-matrix-inequality)

Su `theta1` (SDPLIB), la misura storica sul CBF originale superava il
limite di 60 s. Il nuovo percorso costruisce internamente il duale con
104 vincoli al posto dei 1.275 link, poi verifica la coppia primale-duale
nelle unità del modello originale.

| Istanza | Primal 2026-11-19 (s) | Primal 2026-11-23 (s) | Clarabel 2026-11-19 (s) | SCS 2026-11-19 (s) |
|---|---:|---:|---:|---:|
| `theta1` | >60 | 4.426 | 0.4421 | 0.0445 |

Con una build `-O2`, un thread e tolleranze `1e-8`, il CBF originale
restituisce `OPTIMAL` in 3 solve su 3. I tempi di `PRIMAL_optimize` vanno
da 4.418 a 4.454 s. L'obiettivo primale è `23.00000000871891`, il gap
relativo `2.06e-9` e la massima violazione pubblica `3.34e-9`,
incluse le verifiche di appartenenza al cono PSD. I tempi dei riferimenti
provengono dalla tabella del 19 novembre.
[Derivazione e mappa dei moltiplicatori](algorithms/semidefinite_programming.md#solving-an-affine-matrix-inequality-in-dual-form)

#### Inammissibilità SDP CBLIB

Due uguaglianze nei CBF originali restringono il blocco PSD da 10 a 8
e poi a 5 coordinate. Sulla faccia residua la terza uguaglianza impone che
la somma di due elementi diagonali non negativi valga `-1`, `-1` e `-2`
nelle tre istanze rispettivamente. Primal riconosce la contraddizione
nel presolve e restituisce `rc=1002`, `prosta=PRIM_INFEAS` e
`solsta=UNKNOWN`. I getter del punto e del raggio duale rispondono
`ERR_ARG`.

| Istanza | Primal `0d99119`, prima | Primal 25/11 (ms) | Clarabel 25/11 (ms) | Esito Clarabel |
|---|---|---:|---:|---|
| `infeas_clean_10_10_1` | rc=1007 (3.001 s) | **0.010** | 3.661 | `PrimalInfeasible` |
| `infeas_clean_10_10_3` | rc=1007 (2.927 s) | 0.009 | 3.072 | `AlmostPrimalInfeasible` |
| `weak_clean_10_10_3` | rc=1007 (3.053 s) | 0.010 | 7.492 | `AlmostSolved` |

Verifica del 25 novembre 2026 a un thread e tolleranze `1e-8`.
Primal `ffd4cf4`, build `-O2`, dà lo stesso verdetto in 21 prove
misurate per istanza. I tempi sono le mediane di quelle prove e di
cinque solve per Clarabel 0.11.1, con costruzione del solver inclusa
per Clarabel. La lettura del CBF e la conversione in dati triangolari
sono fuori dai tempi. Il grassetto indica il tempo minore sulla riga
con lo stesso verdetto esplicito.
[Prova per riduzione facciale](algorithms/semidefinite_programming.md#detecting-infeasibility-on-coordinate-faces)

### Verifica CBLIB infeas_clean_10_10_3 del 2026-11-28

Primal dimostra l'inammissibilità per riduzione facciale in 10 µs.
Clarabel 0.11.1 restituisce `AlmostPrimalInfeasible` in 3,182 ms.
Il suo raggio supera un controllo indipendente sul CBF originale
in tutte le 42 prove. Normalizzato a $b^\top y=-1$, il raggio
ha un residuo massimo di stazionarietà pari a `3.26e-9`.

È possibile verificare il verdetto anche senza tolleranze. Per
$\langle A_i,X\rangle=b_i$, con $b_i$ pari all'opposto del termine
`BCOORD`, si moltiplicano i coefficienti normalizzati del raggio
per $10^5$ e li si arrotonda agli interi. Si ottiene questo vettore
nell'ordine delle righe del CBF.

```text
297464836238 35671378 354272 -23018 -103077 100622 -57638 -19550 -16542 -45550
```

Il prodotto esatto $b^\top y$ vale $-99997$. Tutti i pivot della
fattorizzazione $LDL^\top$ razionale della matrice
$\sum_i y_i A_i$ sono positivi. Per un eventuale $X\succeq0$,
il prodotto di traccia con questa matrice dovrebbe essere non
negativo, in contraddizione con $b^\top y<0$.

I tempi sono le mediane di due serie da 21 solve intercalati a un thread
con tolleranze `1e-8`. Le due mediane di Primal sono 9 e 11 µs,
quelle di Clarabel 3,081 e 3,283 ms. Lettura del CBF, costruzione dei solver e verifica
dei certificati sono fuori dai tempi. SCS non ha prodotto un
certificato valido nel ricontrollo. Su `weak_clean_10_10_3` manca
un verdetto comparabile da parte dei riferimenti.

### Verifica CBLIB design A ed E del 2026-11-29

Due serie intercalate da 21 prove sui CBF originali a un thread,
dopo riscaldamento. Primal misura `PRIMAL_optimize` con build
`-O2`. Pajarito 0.8.3 misura `optimize!`, con HiGHS 1.26.0
per il master e Clarabel 0.11.1 per i sottoproblemi conici.
I tempi escludono lettura e costruzione per entrambi.

| Istanza | Primal, prima / seconda serie (ms) | Pajarito, prima / seconda serie (ms) | Residuo massimo Primal | Residuo massimo Pajarito |
|---|---:|---:|---:|---:|
| `expdesign_A_8_4` | **1.174 / 1.179** | 28.961 / 28.687 | 2.23e-16 | 8.98e-10 |
| `expdesign_E_8_4` | **0.686 / 0.684** | 16.322 / 15.813 | 2.23e-16 | 2.23e-16 |

Il controllo ricalcola le righe, gli autovalori minimi dei blocchi PSD
e l'integralità sui CBF. Pajarito riporta `OPTIMAL` con il limite
uguale all'incumbent. Primal pubblica `INTEGER_OPTIMAL` dopo il
confronto tra il punto ammissibile e il limite spettrale, entro
`1e-8`. Lo scarto scalato massimo tra gli obiettivi è `2.03e-9`.
[Enumerazione con certificati spettrali](algorithms/mixed_integer_optimization.md#small-integer-a--and-e-optimal-designs)

### Verifica CBLIB demb761 del 2026-11-29

Due serie intercalate da 21 misure del solo solve a un thread sul
CBF originale. Per Primal e Clarabel 0.11.1 il controllo indipendente
ricompone fattibilità primale e duale dei coni, stazionarietà e gap
con il termine costante dell'obiettivo. La soglia di confronto è
`1e-8`. Il limite interno di Clarabel è `5e-11`.

| Solver | Prima serie (µs) | Seconda serie (µs) | Residuo massimo | Gap relativo massimo | Obiettivo |
|---|---:|---:|---:|---:|---:|
| Primal | **78** | **73** | 3.24e-11 | 5.05e-14 | 22.31086285299143 |
| Clarabel 0.11.1 | 649 | 629 | 3.91e-9 | 2.58e-12 | 22.31086285498768 |

SCS 3.3.1 ha riportato `solved inaccurate` nel controllo da 21
misure, con residuo `1.98e-5` e gap relativo `3.12e-7`. Il
risultato di Pajarito del 19 novembre resta nella tabella completa.
[Avvio e correzione del Newton ridotto](algorithms/exponential_cone.md#reducing-grouped-exponential-epigraphs)

### Verifica QAFIRO del 2026-11-29

Due serie intercalate da 21 misure su un thread, build `-O2`,
con solve a partire dal modello Maros–Mészáros. I tempi escludono
lettura e costruzione. Il riferimento verifica le condizioni KKT
contro la matrice e i bound del file MAT originale a `1e-8`.

| Solver | Prima serie (µs) | Seconda serie (µs) | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|
| Primal `94d4367` | 614 | 603 | 4.50e-13 | 3.78e-11 |
| Primal, KKT sparso | **106** | **106** | 2.97e-13 | 8.46e-10 |
| Clarabel 0.11.1 | 133.7 | 135.3 | 8.36e-15 | 2.31e-10 |
| SCS 3.3.1 | 140.2 | 141.5 | 1.01e-12 | 9.51e-13 |
| HiGHS ✗ | 335 | 343 | 2.55e-6 | 2.91e-5 |

Lo scarto massimo dell'obiettivo di Primal dalla base, scalato
per `1 + |obiettivo|`, è `1.06e-9`. Il calo di tempo è dell'83%
rispetto alla base e del 21% rispetto al riferimento valido più
rapido. `CVXQP1_S`, `PRIMAL1`, `DUAL1` e `HS118` confermano il
risultato KKT delle misure precedenti. [KKT sparso per QP](algorithms/quadratic_programming.md#direct-factorization-of-the-sparse-kkt-system)

### Verifica SDPLIB hinf1 del 2026-12-04

Due serie da 15 solve intercalati a un thread, dopo riscaldamento,
sugli stessi dati SDPA. Il tempo del riferimento include Clarabel
0.11.1, una seconda solve con congruenza adattata al punto iniziale
e la rifinitura QR sulla barriera log-det. Si riportano le due
mediane del preset valido più rapido tra i tre ripetuti.

| Solver | Prima serie (ms) | Seconda serie (ms) | Obiettivo primale | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|---:|
| Primal | **2.048** | **2.122** | 2.032600777938155 | 5.10e-13 | 5.57e-9 |
| Clarabel + QR | 5.600 | 5.652 | 2.032600734302236 | 5.02e-13 | 2.05e-9 |

Lo scarto relativo degli obiettivi è `8.62e-9`. Il controllo
ricostruisce i blocchi dai coefficienti SDPA e verifica
stazionarietà, coni e gap a `1e-8`. Un controllo aggiuntivo
$LDL^\top$ razionale conferma pivot primali positivi in ogni prova.
La sola solve Clarabel diretta conserva l'esito storico fuori
criterio. Alcune rifiniture davano valori inferiori con pivot
primali negativi e sono state escluse.
[Barriera log-det per blocchi affini](algorithms/semidefinite_programming.md#a-log-det-barrier-for-small-affine-blocks)

### Verifica CBLIB rsyn0805m del 2026-12-05

`rsyn0805m` ha tre coni esponenziali di scala unitaria controllati da
variabili binarie. Primal restituisce `INTEGER_OPTIMAL` sul CBF
originale, con obiettivo `-1296.1206029198897` e limite inferiore
`-1296.120602934488`. Il presolve affine reversibile riduce il modello
a 65 colonne, di cui 30 binarie. Il branch-and-bound riusa le basi del
simplesso duale tra nodi e aggiunge tagli di supporto quando un punto
intero viola un cono.

| Confronto | Prove per serie | Primal, mediane (s) | Riferimento, mediane (s) | Residuo massimo del riferimento | Gap relativo del riferimento |
|---|---:|---:|---:|---:|---:|
| HiGHS 1.15.1 + approssimazione esterna | 9 | **0.254428 / 0.256149** | 0.646898 / 0.649593 | 1.05e-10 | 4.10e-12 |
| Pajarito 0.8.3 + HiGHS 1.26.0 + Clarabel 0.11.1 | 5 | **0.258620 / 0.254032** | 1.943259 / 1.883917 | 5.93e-11 | 6.77e-13 |

Ogni confronto usa due serie intercalate a un thread, dopo il
riscaldamento. Le tabelle principali riportano la mediana delle due
mediane nel confronto con il riferimento più veloce. Il tempo di Primal
copre `PRIMAL_optimize`. Quello di HiGHS include la costruzione del
master intero con 25 tangenti per cono tra 0 e 2.4, la rifinitura LP
a binarie fissate e un secondo solve del master con tangenti aggiuntive
per certificare il limite globale. Pajarito risolve il modello conico
originale e il tempo copre la sola ottimizzazione a caldo.

Un controllo indipendente ricalcola dal CBF vincoli lineari, coni,
interezza e obiettivo. Per Primal la violazione massima è `1.10e-9`
e il gap relativo è `5.63e-12`. Lo scarto scalato massimo tra gli
obiettivi dei tre metodi è `2.63e-11`, entro il criterio comune di
`1e-8`. [Derivazione dei tagli con attivazione binaria](algorithms/mixed_integer_optimization.md#exponential-cones-controlled-by-binary-gates)

### Verifica CBLIB su formulazioni equivalenti del 2026-12-04

I confronti usano i CBF originali per Primal. I riferimenti risolvono
formulazioni equivalenti e ricostruiscono una risposta verificata nei
coefficienti originali. I tempi includono trasformazione, solve e
ricostruzione e sono misurati a un thread, dopo il riscaldamento.
Ogni coppia riporta due mediane di serie intercalate.

| Istanza | Primal (ms) | Riferimento (ms) | Prove per serie | Residuo massimo dei punti o del certificato di riferimento |
|---|---:|---:|---:|---:|
| `kpart_diw.15.4.29` | **2.550 / 2.603** | 595.554 / 670.157 (HiGHS) | 9 | 1.37e-9 |
| `expdesign_D_12_6` | **0.458 / 0.449** | 9.841 / 9.614 (SLSQP + branch and bound) | 9 | 8.89e-16 |
| `expdesign_D_16_8` | **2.091 / 2.074** | 41.879 / 41.752 (SLSQP + branch and bound) | 9 | 9.20e-16 |
| `rt_2x4_3bars` | **28.757 / 28.808** | 12919.657 / 12879.185 (HiGHS + tagli PSD) | 3 | 7.53e-16 |
| `port_16_12_4_b_1` | **86.997 / 85.564** | 12591.255 / 11985.515 (Clarabel + SLSQP per blocchi) | 3 | 9.29e-16 |
| `weak_clean_10_10_3` | **0.008 / 0.009** | 0.922 / 0.979 (Clarabel + riduzione facciale) | 21 | 1.53e-10 |

Per il partizionamento, HiGHS 1.15.1 riceve una variabile binaria
per gruppo ammissibile, una copertura esatta per vertice e il limite
di quattro gruppi. Entrambi certificano `-95` con gap zero. La
DP di Primal visita soltanto i resti raggiungibili, con una mediana
di 2.577 ms rispetto ai 18.999 ms della verifica precedente.
[DP di partizione](algorithms/mixed_integer_optimization.md#partitions-encoded-by-a-psd-matrix)

Per i due design, il riferimento usa SLSQP di SciPy 1.18.1 per
scegliere un punto continuo in ogni box intero. Il limite viene
dalla massimizzazione della traccia sul box con il vincolo di
budget. Il lift di Cholesky verifica il CBF originale. Il massimo
gap relativo è `4.95e-11`. Su `expdesign_D_12_6` anche HiGHS
con tagli di supporto log-det certifica lo stesso ottimo in
1.262046 s, mediana di due serie da cinque prove.
[Limite sul determinante](algorithms/mixed_integer_optimization.md#small-integer-d-optimal-designs)

Su `rt_2x4_3bars`, HiGHS risolve un master intero al quale si
aggiungono le disuguaglianze $v^\top Xv\ge0$ per gli autovettori
che separano un candidato dal cono PSD. Quando il candidato è
ammissibile nel CBF, il limite del master chiude il gap relativo
a `2.51e-14`. Il valore certificato è `3.08113883008`.

Sul portafoglio 16×12×4, il riferimento enumera i supporti
nei tre blocchi indipendenti e combina i limiti per quota e
indicatore condiviso. Clarabel risolve i sottoproblemi SOC e PSD.
Per il blocco entropia SLSQP genera il punto e una tangente
convessa fornisce il limite inferiore. Il lift soddisfa anche
il vincolo globale sulla somma dei pesi. Lo scarto scalato
tra gli obiettivi è `2.42e-10`. I gap relativi sono
`3.04e-11` per Primal e `2.49e-10` per il riferimento.
[Separazione dei blocchi](algorithms/mixed_integer_optimization.md#cardinality-constrained-portfolios-with-separate-risk-blocks)

Per lo SDP debolmente inammissibile, due esposizioni con
coefficienti CBF razionali eliminano rispettivamente le coordinate
`{0,1}` e `{2,3,4}`. Clarabel 0.11.1 certifica la faccia
residua con `PrimalInfeasible`. Il raggio normalizzato ha minimo
autovalore `3.88e-11` e residuo di stazionarietà `1.53e-10`.
Il CBF diretto mantiene l'esito storico `AlmostSolved` per Clarabel.
[Certificato per riduzione facciale](algorithms/semidefinite_programming.md#detecting-infeasibility-on-coordinate-faces)

### Verifica CBLIB MIP EXP del 2026-12-03

Due serie da 21 solve intercalati per istanza, a un thread, sugli stessi
CBF originali. I tempi escludono lettura, costruzione e riscaldamento.
Primal usa `1e-8`. Pajarito 0.8.3 usa HiGHS 1.26.0 a `1e-10` e
Clarabel 0.11.1 a `1e-11` su `syn05m` e `syn10m`. Per `synthes2`
il preset valido più rapido usa Clarabel a `1e-10`, passo massimo
`0.98` ed equilibratura disattivata.

| Istanza | Primal serie 1 / 2 (ms) | Pajarito serie 1 / 2 (ms) | Residuo massimo Primal | Gap relativo massimo Primal |
|---|---:|---:|---:|---:|
| `syn05m` | **2.182 / 2.234** | 58.351 / 61.121 | 9.95e-14 | 2.72e-16 |
| `syn10m` | **23.625 / 24.141** | 33.956 / 35.127 | 9.95e-14 | 3.59e-16 |
| `synthes2` | **3.824 / 3.748** | 46.106 / 44.745 | 8.32e-9 | 9.38e-14 |

Il controllo indipendente applica `1e-8` ai residui delle righe, dei
coni e dell'interezza, oltre al gap dal limite dell'obiettivo e allo
scarto scalato fra solver. Pajarito ha residuo massimo `9.92e-9`,
gap `1.12e-10` e scarto scalato dell'obiettivo al più `3.15e-9`.
Su `synthes2` sono stati misurati anche due preset con passo massimo
`0.95` e tolleranza interna `1e-12`. Le rispettive mediane delle
due serie sono 47.444 ms con equilibratura e 48.001 ms senza, con
residui inferiori a `2.10e-10`.
[Enumerazione delle scelte binarie](algorithms/mixed_integer_optimization.md#small-binary-models-with-unit-exponential-cones)

### Verifica CBLIB batchdes del 2026-12-03

Due serie di 21 solve intercalati sul CBF originale, a un thread, dopo il
riscaldamento. I tempi escludono lettura e costruzione dei modelli. Primal
usa `1e-8`. Pajarito 0.8.3 usa HiGHS 1.26.0 e Clarabel 0.11.1, con
tolleranza `1e-10` nel master e `1e-11` nelle rilassate coniche.

| Solver | Prima serie (ms) | Seconda serie (ms) | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|
| Primal | **0.356** | **0.379** | 7.28e-12 | 2.65e-13 |
| Pajarito | 24.130 | 24.101 | 3.17e-10 | 3.05e-11 |

Il controllo indipendente verifica righe, bound, coni e interezza nel
CBF originale per tutti i punti, oltre al gap dal limite inferiore.
Gli obiettivi sono `167427.65711470254` e `167427.65710432868`, con
scarto scalato `6.20e-11`. Primal è circa 66 volte più rapido sulla
mediana delle due serie.
[Riduzione dell'allocazione a un intervallo](algorithms/mixed_integer_optimization.md#two-resource-exponential-allocation)

### Verifica Netlib share2b del 2026-12-02

Due serie intercalate di 21 misure a un thread, con lo stesso MPS
e il controllo a `1e-8` sulle unità originali. I tempi riguardano il
solo solve. Primal riutilizza il fattore simbolico del Gram LP e
fattorizza il Gram già regolarizzato senza una seconda equilibratura.

| Solver | Prima serie (µs) | Seconda serie (µs) | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|
| Primal `e77e71d` | 539 | 551 | 6.60e-9 | 1.17e-9 |
| Primal | **508** | **507** | 6.60e-9 | 1.17e-9 |
| Clarabel 0.11.1 | 518.0 | 522.5 | 4.74e-11 | 9.80e-13 |
| HiGHS 1.15.1 | 821.3 | 830.2 | 6.81e-13 | 2.12e-15 |
| SCS 3.3.1 ✗ | 2155 | 2171 | 1.03e-7 | 1.69e-10 |

Il guadagno sul riferimento valido più rapido è del 2–3% nelle due
serie. Le cinque vittorie Netlib già pubblicate sono confermate e il
massimo residuo sui sei casi resta `6.60e-9`.
[Fattorizzazione delle equazioni normali](algorithms/interior_point.md#sparse-engine-normal-equations)

### Verifica Netlib LP del 2026-12-02

Due serie intercalate da 21 prove del solo solve, dopo riscaldamento,
su un thread e sugli stessi MPS. Le build Primal sono `-O2`. La
misura indipendente usa le righe e i bound originali per verificare
fattibilità primale, segni dei moltiplicatori, stazionarietà e gap
relativo a `1e-8`. Clarabel 0.11.1 usa tolleranze interne `1e-10`
e `1e-11` su `adlittle` e `stocfor1`. Il residuo con `1e-10`
su questi due casi superava la soglia del confronto.

| Istanza | Primal `f989f62` (µs) | Primal (µs) | Clarabel (µs) | Residuo massimo Primal | Gap relativo massimo Primal |
|---|---:|---:|---:|---:|---:|
| `afiro` | 91 / 82 | **76 / 69** | 95.2 / 87.2 | 2.14e-14 | 6.11e-17 |
| `adlittle` | 595 / 588 ✗ | **373 / 366** | 396.4 / 394.3 | 3.16e-9 | 6.03e-11 |
| `blend` | 1012 / 1000 | **393 / 393** | 402.4 / 406.8 | 3.01e-14 | 5.68e-16 |
| `sc50a` | 307 / 313 | **131 / 131** | 175.8 / 178.8 | 2.85e-14 | 2.19e-16 |
| `share2b` | 1234 / 1251 | 525 / 541 | **509.7 / 517.5** | 6.60e-9 | 1.17e-9 |
| `stocfor1` | 1870 / 1861 ✗ | **355 / 349** | 620.0 / 614.4 | 9.10e-13 | 2.66e-16 |

Ogni coppia riporta le mediane delle due serie. La tabella riassuntiva
e il README riportano la mediana delle due mediane. HiGHS 1.15.1
rispetta la soglia su tutti e sei i casi. SCS 3.3.1 la rispetta su
`afiro`. Il residuo originale della base è `2.25e-5` su `adlittle`
e `1.05e-8` su `stocfor1`. Il margine su `blend` è tra il 2% e il
4% nelle due serie. [Equazioni normali e recupero della base](algorithms/interior_point.md#sparse-engine-normal-equations)

### Verifica Netlib afiro del 2026-11-28

Il tableau automatico di Primal riduce il tempo da 120,5 a 84,0 µs.
La forma standard dopo presolve ha 33 righe e 57 colonne.

| Solver | Mediana (µs) | Obiettivo | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|
| Primal `f2adf55` | 120,5 | -464.7531428571428 | 7.11e-14 | 0 |
| Primal | **84,0** | -464.7531428571428 | 7.11e-14 | 0 |
| Clarabel 0.11.1 | 93,0 | -464.7531428529684 | 3.84e-10 | 2.25e-11 |
| HiGHS 1.15.1 | 236,8 | -464.7531428571429 | 1.42e-14 | 6.11e-17 |
| SCS 3.3.1 | 269,6 | -464.7531428571400 | 3.75e-12 | 6.36e-15 |
| SCIP 10.0.2 | 334,2 | -464.7531428571429 | 1.14e-13 | 1.23e-16 |

I tempi escludono la lettura MPS e la costruzione del solver, a un
thread. Ogni cella è la mediana di due mediane da 21 solve intercalati
dopo il riscaldamento. SCIP è stato misurato in una serie da 21 solve.
Il controllo del modello originale usa il criterio comune `1e-8` su
ammissibilità, stazionarietà e gap. Per SCIP verifica il punto primale
e il bound duale pubblicato. Clarabel usa tolleranze interne `1e-10`
per raggiungere il criterio nelle unità originali. Il tempo Pajarito
della tabella principale proviene dalla misura precedente.
[Selezione del simplesso](algorithms/simplex.md#which-engine-runs)

### Vittorie confermate sulle istanze pubbliche

Il grassetto nella tabella del 19 novembre indica il minimo di **un singolo
run**. Dopo cinque solve per cella e tre batch caldi per i riferimenti
Julia, Primal risulta primo in due delle cinque righe ricontrollate.

| istanza | Primal mediana 5 | migliore rivale | esito |
|---|---:|---:|---|
| `ex1223a` | 0.0110 | Pajarito 0.0167 | Primal primo (confermato) |
| `HS21` | 0.000031 | Clarabel 0.000041 | Primal primo (confermato) |
| `beck751` | 0.000748 | Clarabel 0.000392 | **Clarabel primo** |
| `afiro` | 0.000131 | Clarabel 0.000116 | **Clarabel primo** |
| `sc50a` | 0.000347 | HiGHS 0.000221 | **HiGHS primo** |

La tabella `Public instance sets` del README raccoglie le vittorie
confermate nei confronti ripetuti. Ogni riga mostra il riferimento più
rapido fra quelli che raggiungono lo stesso obiettivo verificato o lo
stesso verdetto di inammissibilità. Le mediane di `afiro` e `sc50a`
restano qui insieme agli altri esiti del confronto.
[Public instance sets nel README](README.md#public-instance-sets)

### Verifica mirata del 2026-11-24

La riduzione dei vincoli log-sum-exp porta il sistema di Newton di
`beck751` dall'ordine 134 all'ordine 8. Le cinque disequazioni ridotte
contengono gli stessi 18 termini esponenziali del CBF.
[Derivazione e verifica sul modello originale](algorithms/exponential_cone.md#reducing-grouped-exponential-epigraphs)

| Istanza | Primal prima (ms) | Primal ridotto (ms) | Clarabel solo solve (ms) | Clarabel costruzione e solve (ms) |
|---|---:|---:|---:|---:|
| `beck751` | 0.657 | **0.029** | 0.331 | 0.467 |
| `rijc781` | 7.282 | **0.020** | 0.056 | 0.151 |

Media delle mediane di due serie da 21 prove intercalate, senza debug,
un thread e tolleranze `1e-8`. Primal è compilato con `-O2` e i tempi
coprono `PRIMAL_optimize`. Clarabel 0.11.1 usa gli stessi CBF senza
includere la lettura dei file o la conversione delle matrici. La build
Primal di partenza ha le correzioni SDP del 23 novembre e precede la
riduzione log-sum-exp.

Primal restituisce `OPTIMAL` in 42 solve su 42 per caso. Su `beck751`
l'obiettivo vale `7.500952151967790`, la massima violazione originale è
`1.69e-10`, il gap relativo è `2.13e-11` e lo scarto obiettivo scalato
rispetto a Clarabel è `5.74e-10`. Su `rijc781` i valori corrispondenti
sono `-4.414286537325904`, `4.36e-10`, `1.45e-10` e `8.28e-9`.

### Verifica SDPLIB del 2026-11-24

I tre SDP rimasti aperti dopo le verifiche del 23 novembre ora restituiscono
`OPTIMAL` in cinque solve su cinque nei CBF originali. Build `-O2`, un
thread, tolleranze `1e-8`, fattore near-optimal pari a 1. I tempi sono
mediane di `PRIMAL_optimize`, con lettura dei file esclusa.

| Istanza | Primal 19/11 | Primal 24/11 (ms) | Obiettivo primale | Gap relativo | Violazione massima |
|---|---|---:|---:|---:|---:|
| `mcp100` | >60 s | 56.368 | 226.1573515174849 | 1.51e-9 | 2.22e-16 |
| `qap5` | >60 s | 232.564 | -435.9999990000009 | 3.01e-9 | 5.12e-11 |
| `hinf1` | rc=1007 | 1.731 | 2.032600777938155 | 5.56e-9 | 5.10e-13 |

Su `mcp100` la barriera lavora sulla sola diagonale libera, mentre
`qap5` e `hinf1` usano QR sulle matrici scalate dalla Cholesky della
barra. `hinf1` usa una fase I con uno shift comune ai tre blocchi.
[`mcp100` e la diagonale libera](algorithms/semidefinite_programming.md#a-log-det-barrier-for-a-free-diagonal) ·
[QR, recupero duale e fase I](algorithms/semidefinite_programming.md#a-log-det-barrier-for-small-affine-blocks)

Il confronto ripetuto su `mcp100` usa tre solve intercalati a un thread
e tolleranze `1e-8`. Clarabel 0.11.1 e SCS 3.3.1 ricevono la stessa
LMI originale in forma triangolare scalata. I tempi dei riferimenti
escludono la costruzione del solver.

| Primal (ms) | Clarabel (ms) | SCS (ms) |
|---:|---:|---:|
| **56.361** | 166.745 | 851.940 |

I tre solver dichiarano l'ottimo in tutte le prove, con scarto scalato
degli obiettivi entro `4.22e-9` rispetto a Primal.

### Verifica SDPLIB control1 del 2026-11-29

Primal conserva il duale equilibrato da 21 equazioni. Per formare il
sistema di Schur, usa le sole entrate non nulle dei coefficienti PSD
nei prodotti $W A_i$ e nelle tracce con $A_j$.
[Prodotti e tracce con coefficienti sparsi](algorithms/semidefinite_programming.md#sparse-coefficients-in-the-schur-system)

| Solver | Serie 1 (ms) | Serie 2 (ms) | Mediana delle serie (ms) | Residuo massimo | Gap relativo massimo |
|---|---:|---:|---:|---:|---:|
| Primal `22d85f2` | 4,173 | 4,035 | 4,104 | 2.91e-11 | 3.24e-9 |
| Primal | **3,231** | **3,222** | **3,227** | 2.91e-11 | 3.24e-9 |
| Clarabel 0.11.1 | 3,398 | 3,392 | 3,395 | 2.14e-10 | 1.39e-11 |

Due serie da 21 solve intercalati a un thread. Primal (`-O2`) usa
tolleranze `1e-8` e fattore near-optimal 1. Clarabel usa tolleranze interne
`1e-10` e decomposizione cordale disattivata. I tempi escludono lettura e
costruzione. Il controllo sul file SDPA originale verifica i blocchi
PSD primali e duali, la stazionarietà e i due obiettivi. Primal dà
`17.78462676484463` nelle due build. Clarabel dà `17.78462672036038`,
con scarto scalato `1.22e-9` rispetto a Primal.

Hypatia 0.11.0, misurato a parte sullo stesso SDPA in serie da 21
prove, restituisce `Optimal` a `1e-8` e `1e-9` in 1,447 e
1,533 ms. I residui originali sono rispettivamente `4.63e-7` e
`1.86e-7`. A `1e-10` restituisce `NumericalFailure` in 3,053 ms,
con residuo `4.01e-8`. Anche le due serie senza scaling escono dal
criterio `1e-8`. La cella con ✗ conserva il suo tempo più basso
assieme all'indicazione di accuratezza. Il tempo di SCS nella tabella
principale proviene dalla rilevazione precedente.

### Verifica SDPLIB control1 del 2026-11-28

Il duale equilibrato riduce il sistema da 70 uguaglianze di collegamento
a 21 equazioni, una per variabile scalare. Primal ricostruisce i blocchi
primali e duali e verifica le tolleranze nelle unità del modello originale.
[Derivazione del duale](algorithms/semidefinite_programming.md#solving-an-affine-matrix-inequality-in-dual-form)

| Solver | Mediana (ms) | Obiettivo primale | Massimo residuo ricalcolato | Gap relativo massimo |
|---|---:|---:|---:|---:|
| Primal `7ca2820` | 57.441 | 17.78462672722526 | 2.91e-11 | 8.74e-10 |
| Primal | 3.946 | 17.78462676484463 | 2.91e-11 | 3.24e-9 |
| Clarabel 0.11.1 | **3.361** | 17.78462672036038 | 2.14e-10 | 1.40e-11 |

Mediane di 21 solve intercalati a un thread dopo un riscaldamento per
solver. Primal è compilato con `-O2`, usa tolleranze `1e-8` e fattore
near-optimal pari a 1. Clarabel usa tolleranze interne `1e-10` e
decomposizione cordale disattivata. I tempi coprono `PRIMAL_optimize` e
`solve()`. La lettura del CBF e la costruzione di Clarabel sono escluse.
Il controllo indipendente usa il file SDPA originale e verifica i blocchi
PSD, la stazionarietà, l'obiettivo e il gap per ogni prova con lo stesso
criterio `1e-8`. I tempi di SCS e Hypatia nella tabella principale
provengono dalle misure precedenti.

### Verifica SDPLIB control1 e hinf1 del 2026-11-25

Primal `010e435` restituisce `OPTIMAL` su entrambi i modelli in tutte
le 21 prove misurate. I CBF coincidono con la conversione dei file SDPA
originali. Un controllo indipendente ricostruisce entrambi gli obiettivi,
i minimi autovalori dei blocchi e la stazionarietà dai dati SDPA e dalle
soluzioni pubblicate da Primal.

| Istanza | Primal (ms) | Clarabel (ms) | Obiettivo Primal | Gap relativo Primal | Massima violazione Primal |
|---|---:|---:|---:|---:|---:|
| `control1` | 55.899 | **3.418** | 17.78462672722526 | 8.74e-10 | 3.56e-15 |
| `hinf1` | 1.729 | 1.320 ✗ | 2.032600777938155 | 5.56e-9 | 5.10e-13 |

Mediane di 21 solve intercalati a un thread dopo il riscaldamento.
Primal è compilato con `-O2`, usa tolleranze `1e-8` e fattore near-optimal
pari a 1. Clarabel 0.11.1 usa tolleranze interne `1e-10` e decomposizione
cordale disattivata. I tempi coprono `PRIMAL_optimize` e `solve()`.
La lettura dei file e la costruzione del solver Clarabel sono escluse.
Su `control1`, Clarabel concorda sull'obiettivo entro `1.88e-10`
in scala relativa e il massimo residuo ricalcolato è `2.14e-10`.
Su `hinf1`, lo scarto obiettivo di Clarabel supera il criterio comune
di `1e-8`. Il tempo con ✗ indica una solve fuori criterio.

### Verifica power CBLIB del 2026-11-24

Nei modelli HMCR il costo della norma è sufficiente perché esista
un ottimo a perdita positiva zero. Primal risolve il duale dell'LP
ridotto e verifica i moltiplicatori dei coni originali.
[Derivazione della riduzione](algorithms/power_cone.md#when-a-weighted-loss-norm-reduces-to-an-lp)

| Istanza | Primal 19/11 | Primal 24/11 (ms) | SCS 24/11 (ms) | Obiettivo Primal | Gap relativo Primal |
|---|---:|---:|---:|---:|---:|
| `HMCR-n20-m400` | 39.735 s | **2.946** | 52.495 | 0.03457429115475112 | 5.88e-11 |
| `HMCR-n20-m800` | >60 s | **5.703** | 104.136 | 0.03908368729046473 | 2.75e-11 |

Mediane di cinque prove alternate sui CBF originali, a un thread e
tolleranze `1e-8`. Primal copre `PRIMAL_optimize` e usa il fattore
near-optimal pari a 1. SCS 3.3.1 usa la sola solve. Entrambi hanno
dichiarato l'ottimo in tutte le prove. Il massimo scarto obiettivo
scalato è `7.58e-11` tra i due solver. Le massime violazioni originali
di Primal sono `7.11e-15` e `2.49e-14`, rispettivamente. In una serie
separata di cinque solve, Clarabel 0.11.1 risolve `HMCR-n20-m400`
in **15.535 ms** di mediana senza costruzione. Lo scarto scalato
dall'obiettivo di Primal è `3.03e-9`.

### Verifica MIPLIB gt2 del 2026-11-24

Tre prove alternate sul [MPS originale di `gt2`](https://miplib.zib.de/instance_details_gt2.html),
build `-O2`, un thread, `PRIMAL_DPAR_MIO_MAX_TIME=5` e
`PRIMAL_IPAR_MIP_MAX_NODES=999999`. Il tempo al primo punto è la
mediana dei tempi CPU dall'ingresso in `PRIMAL_optimize` al messaggio
`MIP: capacity-priced cover incumbent`. La lettura del MPS è esclusa.

| Build | Tempo al primo punto (ms) | Obiettivo | Esito al limite di tempo |
|---|---:|---:|---|
| `747bdf2` | — | — | `TRM_MAX_TIME`, nessun punto in 3 prove su 3 |
| Con euristica di copertura | 42.3 | 21166 | `TRM_MAX_TIME`, `PRIM_FEAS` in 3 prove su 3 |

`PRIMAL_getsolutioninfo` riporta violazioni nulle sulle righe, sui
bound e sull'interezza in tutte e tre le prove. Il valore coincide
con quello pubblicato da MIPLIB. Una verifica indipendente sui
coefficienti originali restituisce il limite lagrangiano
`933472/45`, che si arrotonda a `20744` per l'obiettivo intero.
Questa verifica del 24 novembre lasciava un divario di 422 unità.
[Euristica e formulazione](algorithms/mixed_integer_optimization.md#shared-capacity-integer-covers)

### Verifica MIPLIB flugpl del 2026-11-30

Due serie intercalate da 21 solve a un thread sul MPS originale.
Si escludono lettura e riscaldamento. La build Primal è `-O2`.
Il controllo sul MPS ricalcola righe, bounds, integralità e
obiettivo. Tutti e tre i solver raggiungono l'ottimo e il limite
1201500 con residui nulli.

| Solver | Prima serie (ms) | Seconda serie (ms) |
|---|---:|---:|
| Primal, DP sulla catena di stati | **0.071** | **0.075** |
| SCIP 10.0.2 | 5.882 | 5.913 |
| HiGHS 1.15.1 | 39.601 | 39.694 |

[Programmazione dinamica su stati interi](algorithms/mixed_integer_optimization.md#bounded-integer-state-chains)

### Verifica MIPLIB gt2 del 2026-11-30

Due serie intercalate da 21 solve a un thread sul MPS originale,
dopo riscaldamento. La build Primal è `-O2`. I tempi escludono
lettura del modello. Tutti i punti restituiti hanno residuo
massimo zero nelle righe, nei bound e nell'integralità sul MPS.
I tre solver riportano l'ottimo e il limite intero pari a 21166.

| Solver | Prima serie (ms) | Seconda serie (ms) |
|---|---:|---:|
| Primal `43a0899` | 44.840 | 45.926 |
| Primal, prova anticipata delle coperture | **9.237** | **9.437** |
| SCIP 10.0.2 | 15.635 | 15.590 |
| HiGHS 1.15.1 | 25.807 | 25.476 |

Primal riduce il tempo di circa il 79% rispetto alla build di base.
SCIP è il riferimento valido più rapido. [Programmazione dinamica e prova di copertura](algorithms/mixed_integer_optimization.md#shared-capacity-integer-covers)

### Verifica MIPLIB gt2 del 2026-11-26

Primal dichiara `INTEGER_OPTIMAL` in tutte le prove sul
[MPS originale di MIPLIB](https://miplib.zib.de/instance_details_gt2.html).
L'incumbent di costo 21166 passa le verifiche originali. La ricerca
esclude ogni combinazione di acquisti a costo intero al più 21165,
verificando se lo stock a costo zero può coprire le domande residue.
Il limite pubblicato coincide con l'incumbent.

| Solver | Mediana (ms) | Obiettivo | Massima violazione originale |
|---|---:|---:|---:|
| Primal `-O2` | 44.372 | 21166 | 0 |
| HiGHS 1.15.1 | 24.667 | 21166 | 0 |
| SCIP 10.0.2 | **14.623** | 21166 | 4.44e-16 |

Cinque solve intercalati dopo il riscaldamento, un thread, lettura MPS
esclusa. Tolleranza di fattibilità e interezza `1e-8`. Tutti e tre
pubblicano lo stesso limite obiettivo. Primal usa una ricerca di 4.944
stati dopo l'euristica di radice.
[Limite e prova](algorithms/mixed_integer_optimization.md#shared-capacity-integer-covers)

### Verifica MIPLIB p0201 del 2026-11-25

Sul [MPS originale](https://miplib.zib.de/instance_details_p0201.html),
la build precedente con l'euristica di `gt2` raggiungeva 7805 a
5 secondi e restituiva `PRIM_FEAS`. Primal ora riconosce i gruppi
binari a scelta unica, le compatibilità locali e i vincoli cumulativi
di riserva. La programmazione dinamica esaurisce gli stati che
possono influenzare le scelte successive e prova l'ottimo.
[Formulazione e verifica](algorithms/mixed_integer_optimization.md#exact-dynamic-programming-for-choice-sequences)

Mediane di cinque prove intercalate sull'MPS originale a un thread,
con tolleranza di ammissibilità `1e-8` e gap MIP assoluto e relativo
impostati a zero. I tempi escludono la lettura del file e comprendono
presolve, ricerca e prova dell'ottimo.

| Primal `-O2` (ms) | SCIP 10.0 (ms) | HiGHS 1.15.1 (ms) | Obiettivo |
|---:|---:|---:|---:|
| **4.656** | 297.278 | 514.129 | 7615 |

I tre solver dichiarano l'ottimo in tutte le prove. La massima
violazione di riga, bound o interezza nel modello originale è zero
per Primal e SCIP e `2.85e-14` per HiGHS.

### Verifica CBLIB expdesign del 2026-11-25

Nella rilevazione del 19 novembre Primal non aveva ottenuto un
verdetto per queste tre taglie. Primal certifica ora i tre ottimi
interi sul CBF originale con un
limite sul determinante. La ricostruzione del punto passa le verifiche
di riga, bound, PSD, cono esponenziale e interezza a `1e-8`.
[Derivazione e implementazione](algorithms/mixed_integer_optimization.md#small-integer-d-optimal-designs)

| Istanza | Primal `-O2` (ms) | Pajarito 0.8.3 (ms) | Obiettivo Primal | Massima violazione Primal |
|---|---:|---:|---:|---:|
| `expdesign_D_8_4` | **0.938** | 45.817 | 0.843306924474911 | 2.46e-16 |
| `expdesign_D_12_6` | 0.472 | — | -0.520249015131837 | 3.20e-16 |
| `expdesign_D_16_8` | 2.238 | — | 2.931336732977901 | 2.90e-16 |

Per `expdesign_D_8_4` i tempi sono mediane di cinque prove intercalate
a un thread, con lettura del CBF esclusa. Pajarito usa HiGHS 1.26.0 e
Clarabel 0.11.1, con gap di arresto `1e-8`. Entrambi i solver dichiarano
l'ottimo in tutte le prove. Pajarito restituisce `0.843306920413041`
con massima violazione originale `1.44e-9`.

Per le due taglie più grandi, i tempi sono mediane di tre prove a un
thread sul CBF originale, con lettura esclusa. Primal certifica tre
ottimi su tre per taglia. La ricerca chiude 23 e 55 box, con gap
assoluti rispettivamente `6.27e-12` e `1.38e-11`. La precedente
enumerazione di `expdesign_D_12_6` richiedeva una mediana di
`4156.184 ms`. I valori storici `-0.5202525` e `2.931324` venivano
da punti controllati con tolleranza esponenziale `5e-6`.

Nel nuovo confronto a un thread Pajarito dichiara `OPTIMAL` a
`0.9609619516` per la 12×6 e restituisce `OTHER_ERROR` per la 16×8
in tutte e cinque le prove. La tabella riporta il tempo dei confronti
in cui entrambi i solver verificano lo stesso ottimo.

### Verifica CBLIB kpart del 2026-11-25

Su `kpart_diw.15.4.29` Primal riconosce una partizione di 15 vertici
in al massimo quattro gruppi, filtra i gruppi con i vincoli di capacità
e certifica il minimo con programmazione dinamica su sottoinsiemi.
[Derivazione e verifica](algorithms/mixed_integer_optimization.md#partitions-encoded-by-a-psd-matrix)

| Istanza | Primal `-O2` (ms) | Obiettivo Primal | Massima violazione originale |
|---|---:|---:|---:|
| `kpart_diw.15.4.29` | 18.999 | -95 | 1.37e-9 (PSD) |

Mediana di cinque solve a un thread sul CBF originale, con lettura
esclusa e tutte le verifiche a `1e-8`. Primal restituisce
`INTEGER_OPTIMAL` in ciascuna prova. Un ricalcolo dai coefficienti
del CBF dà violazione PSD `1.363637e-9` e violazioni lineari e intere
nulle. HiGHS conferma `-95` con gap zero sulla formulazione
indipendente a colonne-gruppo. La rilevazione originale riporta `-94`.
Nel confronto aggiornato Pajarito 0.8.3 termina a 60 secondi con
`TIME_LIMIT` e senza una soluzione pubblicata.

### Verifica CBLIB portafogli del 2026-11-25

Primal risolve i tre CBF originali con un bound globale ottenuto
separando i blocchi di rischio SOC, EXP e PSD per quota di indicatori.
La ricostruzione passa tutte le verifiche nel modello originale.
[Derivazione e implementazione](algorithms/mixed_integer_optimization.md#cardinality-constrained-portfolios-with-separate-risk-blocks)

| Istanza | Primal `-O2` (ms) | Pajarito 0.8.3 (ms) | Obiettivo Primal | Gap assoluto | Massima violazione pubblica |
|---|---:|---:|---:|---:|---:|
| `port_12_9_3_a_1` | **4.568** | 17246.444 | -0.033218552320920 | 1.67e-11 | 1.12e-16 |
| `port_12_9_3_b_1` | **3.490** | 6600.786 | -0.034704950687185 | 2.11e-11 | 1.12e-16 |
| `port_16_12_4_b_1` | 90.776 | — | -0.044015542534373 | 3.31e-11 | 1.12e-16 |

Mediane di cinque solve per istanza a un thread dopo una prova di
riscaldamento, con lettura CBF esclusa. Primal restituisce
`INTEGER_OPTIMAL` in ogni prova, con tolleranze di fattibilità e gap a
`1e-8`. Un ricalcolo dai coefficienti dei CBF dà violazioni al più
`1.9e-18`. Clarabel 0.11.1, con gli indicatori fissati, conferma
l'obiettivo di ciascun sottoproblema continuo entro `8.6e-9`.

I tempi di Pajarito sono mediane di due solve per istanza dopo una prova
di riscaldamento, con HiGHS 1.26.0 e Clarabel 0.11.1 a un thread.
Pajarito dichiara `OPTIMAL` sui due casi 12×9×3 e concorda con Primal
sull'obiettivo entro `1.3e-9`. Il massimo residuo ricalcolato sui CBF
è `9.01e-10`. La tolleranza di fattibilità di Pajarito è `1e-9` per
`a_1` e `1e-8` per `b_1`. Sul 16×12×4 Pajarito termina con
`TIME_LIMIT` dopo 75 s.

### Verifica CBLIB selezione binaria con PSD del 2026-11-26

Primal verifica l'ottimo intero sui due CBF originali con tolleranze
di fattibilità e gap a `1e-8`. I tempi sono mediane di 21 solve
a un thread dopo il riscaldamento. Build `-O2`, lettura esclusa.
[Derivazione e implementazione](algorithms/mixed_integer_optimization.md#binary-selection-in-affine-psd-constraints)

| Istanza | Primal (ms) | Pajarito (ms) | Obiettivo Primal | Gap assoluto Primal |
|---|---:|---:|---:|---:|
| `clsq_random_32_2_a` | **2.406** | 11626.202 | 7.148545410477668 | 1.15e-11 |
| `rt_2x4_3bars` | 30.947 | — | 3.081138830080000 | 4.65e-13 |

Su `clsq_random_32_2_a`, i maggioranti di rango uno riducono la
ricerca a 3.300 nodi e nove fattorizzazioni delle matrici originali.
Su `rt_2x4_3bars`, l'enumerazione per costo chiude dopo 17.756
supporti. Il ricalcolo indipendente sui coefficienti dei CBF dà
violazioni al più `7.53e-16`, mentre la massima violazione
pubblicata è `8.89e-16`.

Per `clsq_random_32_2_a`, Pajarito 0.8.3 con HiGHS 1.26.0 e
Clarabel 0.11.1 ottiene `OPTIMAL` a `7.148545410339251` in due
prove dopo il riscaldamento. Il massimo residuo originale è
`3.96e-11`. Su `rt_2x4_3bars`, la nuova misura di Pajarito termina
con un errore LAPACK sia con Clarabel sia con Hypatia 0.11.0.
L'enumerazione indipendente dei supporti fino al costo trovato
conferma l'ottimo di Primal.

## 3. Come estendere

```sh
mkdir -p out
python3 -m venv out/benchmark-venv
out/benchmark-venv/bin/python -m pip install numpy scipy highspy scs clarabel
```

Con `highspy` installato `run_bench.py` lo usa al
posto del fallback SciPy; `clarabel`/`scs` alimentano `bench/conic_ref.py`.

- Per **istanze più grandi** (netlib grandi: `bandm`, `beaconfd`, `e226`,
  `israel`) alzare `--timeout` in `run_bench.py`.
- Il conico (SOCP/SDP) è in `bench/conic_bench.c` (PrimalSolver) +
  `bench/conic_ref.py` (Clarabel/SCS) perché MPS non esprime i coni.

## 3-bis. Conico: PrimalSolver vs Clarabel e SCS (2026-09-24) {#conico}

Stesse istanze di `bench/conic_bench.c`, risolte con Clarabel 0.11.1 e SCS 3.3.1
(venv, vedi §3). Obiettivi **a forma chiusa**: SOCP `1/√2`, SDP `-(Σ|v_i|)²`
(v deterministico dallo stesso LCG). Tempo = sola chiamata di solve.

**SOCP** — `min Σ t_k s.t. (t_k, x_2k, x_2k+1) ∈ QUAD, Σ x_i = 1`:

| n | K | PrimalSolver (s) | Clarabel (s) | SCS (s) | obj |
|---|---|---|---|---|---|
| 40 | 20 | 0.0005 | 0.0001 | 0.0002 | 0.70710678 |
| 120 | 60 | 0.0046 | 0.0002 | 0.0006 | 0.70710672 |
| 200 | 100 | 0.0146 | 0.0005 | 0.0009 | 0.70710678 |

**SDP** — `min <C,X> s.t. X_ii = 1, X ⪰ 0, C = −vv'`. Clarabel **ha** il cono PSD
(`PSDTriangleConeT`): lo script lo ometteva solo per l'**ordine del triangolo**
(Clarabel vuole **row-major**, SCS **col-major** — con l'ordine sbagliato
Clarabel risponde `Solved` con metà del valore). Cablato il 2026-09-27:

| d | PrimalSolver (s) | Clarabel (s) | SCS (s) | obj Clarabel | chiuso |
|---|---|---|---|---|---|
| 4 | 0.0021 | 0.0171† | 0.0002 | −9.8323309 | −9.8323309 |
| 5 | 0.0045 | 0.0001 | 0.0002 | −4.7994784 | −4.7994785 |
| 6 | 0.0104 | 0.0002 | 0.0002 | −10.243829 | −10.243829 |
| 7 | 0.0070 | 0.0003 | 0.0004 | −8.1861265 | −8.1861266 |
| 8 | **rc=1007 (non risolve)** | 0.0004 | 0.0005 | −22.164966 | −22.164966 |

† d=4 include un warm-up una-tantum di Clarabel.

**Lettura**: sul conico Clarabel (IPM, Apache-2.0) è **~10–30× più veloce** di
PrimalSolver e con la stessa accuratezza 1e-8; SCS è più veloce ancora ma
**primo-ordine** (obiettivo a ~1e-5). Sull'SDP Clarabel **risolve** (quindi non è
"n/d") e chiude a ~1e-8; SCS resta ~1e-5. Nota PrimalSolver: **d=8 non converge**
(`rc=1007`) — un limite di scalatura del KKT denso da guardare.

## 4. Changelog

| data | cosa |
|---|---|
| 2026-09-24 | Primo giro misurato. Aggiunti `bench/mps_reader.py` + fallback HiGHS-via-SciPy in `bench/run_bench.py` (commit `7e5968f`); 10 netlib + 10 generate; 0 mismatch. |
| 2026-09-24 | Hook opt-in `GMB_LP_SPARSE` in `std_route_method`: la via sparsa chiude ~2.9× del divario LP (102×→36× a 400×200); il residuo è algoritmico. |
| 2026-09-24 | Confronto **conico** con Clarabel 0.11.1 e SCS 3.3.1 (`bench/conic_ref.py`): SOCP e SDP a forma chiusa. Clarabel ~10–30× più veloce sul SOCP; sull'SDP resta solo SCS (first-order, ~1e-5). |
| 2026-09-27 | Giro su `master` (stesso harness). **LP molto più veloci** (lp_400x200 1.73→0.096 s). **Regressione QP trovata e corretta**: dal 2026-09-24 un QP puro con `numvar≤400` veniva dirottato all'encoder RQUAD per un duale esatto (commit del 2026-09-24), a 40–180× di costo (qp_50x25 0.061 s, qp_100x50 4.6 s, qp_200x100 >20 s). La via **densa** è di nuovo il default (stesso primale, `qp_50x25` 0.0017 s, `qp_100x50` 0.040 s, `qp_200x100` 0.267 s); l'encoder resta opt-in con `GMB_QP_CONIC`. Il duale denso per bound **ranged/upper** resta poco accurato (item aperto, `Bugs/(solved) - Duale-QP-Incoerente-Su-Caso-Degenere` §"Aggiornamento", parte 2). |
| 2026-10-03 | Aggiornamento tabella canonica `bench_all.py` con ambiente unico python3.14 (Clarabel 0.11.1, SCS 3.3.1, HiGHS, SCIP). **SOCP ~4.4× più veloce**: `socp_200` 0.0136 s → 0.0031 s tramite routing sparso (`bd2287e`), `spchol_factor_ord` e shift repair `fail_dj` (`79bc958`); divario verso Clarabel ridotto a ~7.7×. **QP consolidato**: `qp_200x100` 0.0411 s. **SDP sweep fino a d=22**: tutti convergenti (`rc=0`), d=8 risolto in 0.0012 s (era `rc=1007`), d=20 in 0.120 s, d=22 in 0.199 s. **Fase M misurata**: la conversione interna è <0.5% del tempo di solve (il divario è interamente computazionale nel solve). |
| 2026-10-03 | **Percorso dedicato HSD** (`3b356f4`): l'HSD opt-in fissa l'eigensolver **two-sided** con cui era calibrato (`dmat_eig_jacobi_twosided` + `g_eig_twosided` in `min_eig`), la produzione tiene il one-sided. `T197` da 2 FAIL a verde: **suite 5030/0**. d=22 resta 0.038 s. |
| 2026-10-03 | Tabella canonica §2 rilanciata (run unico, load ~5) dopo i tre fix + percorso HSD dedicato: `sdp_22` **0.199 → 0.036 s (5.5×)**, `lp_400x200` **0.081 → 0.032 s (2.5×)**, `sdp_20` 0.120 → 0.044. Obiettivi incrociati con tutti i reference (verde). 171/171 sample exit 0, suite 5030/0. |
| 2026-10-03 | **Floor di centratura SDP rimosso per blocchi grandi** (`c689f42`): `maxd≥22` non applica più `sigma≥0.3`. `sdp_22` 110→28 iterazioni, **0.144→0.036 s (4×)**, obiettivo a 1e-6. d=8..21 invariati (effetto caotico per taglia). Suite 5030/0 (T197 via percorso dedicato). |
| 2026-10-03 | **Cache AMD nell'IPM sparso** (`ipm.c` `factor_K`/`spchol_from_dense`): l'ordinamento di `K = AΘA'+δI` era ricalcolato fino a 6×/iterazione (dominava il profilo). Riusato finché il pattern non cambia. **LP 2.0–2.7×** (lp_400x200 0.087→0.032 s), QP ~1.15×; obiettivi identici, suite 5030/0. Commit `1175a06`. |
| 2026-10-03 | **Kernel Jacobi simmetrico a passata singola** (`dmat_eig_jacobi`, `min_eig`): metà dell'aritmetica per rotazione. Famiglia SDP d=4..22 **1.38×** (1.51× a d=22, 2.90× a d=20; d=14 regredisce a 0.32× per il cambio di traiettoria). `T197` (HSD opt-in) era a 2 FAIL, **risolto** da `3b356f4` (percorso dedicato). Commit `edd355b`. |
| 2026-10-03 | **Cache dell'ordinamento AMD in `socp.c`** (`spchol_order`/`spchol_factor_perm` in `linalg.c`): il pattern di `H = G'Q(w)^{-1}G` è costante fra le iterazioni (CSC byte-identico dalla seconda in poi), quindi l'AMD si calcola una volta e si riusa finché il pattern non cambia. **1.14× su `socp_200`** (misura interleaved, 8 coppie). Suite **5030/0** invariata. **Corretta la diagnosi del divario** (v. §2-bis): su SDP d=22 il KKT è 22×22 (non 275) e già riusato; il divario è **142 vs 10 iterazioni** (convergenza), non la fattorizzazione densa. |

| 2026-11-11 | **F161 — eigendecomposizione 3×3 riusata** (`expcone.c`): `nt_eval` e `expcone_scaling` diagonalizzavano due volte `Hs` e `Mid` (6 eig per blocco/iterazione, 3 ridondanti). Memorizzate in `expnt`, aritmetica identica (obiettivi **bit-identici**). Mediane mixed 20×4 **1.16/1.12**, 40×8 **3.26/3.24**, 80×12 **7.25/7.34** ms contro Clarabel 0.24/0.24, 0.53/0.53, 2.55/2.59 (21 coppie interleaved per serie); guardie mirate 945/0. |
| 2026-11-11 | **F162 — metriche exp solo su richiesta** (`expcone.c`): `nt_eval` calcolava `condz` (eig di `Hz`), `mz`, `ms`, `wn` a ogni blocco/iterazione, ma `expcone_nt_metrics` e' chiamata solo sotto `GMB_DBG`. `want_metrics` (0 dallo scaling, 1 dalle metriche) salta 1 eig e i log delle margin. Mediane mixed 20×4 **1.09/1.09**, 40×8 **3.27/3.32**, 80×12 **7.27/7.24** ms; `[expm]` identico, obiettivi bit-identici, guardie 945/0. |
| 2026-11-11 | **F165 — fattori spettrali una volta** (`expcone.c`): `spd_from_eig` chiamava `pow(ev[k],p)` 27 volte (triplo ciclo i,j,k) per applicazione; ora 3, stessa funzione e stesso ordine (bit-identico). Mediane mixed 20×4 **1.06/1.08**, 40×8 **3.15/3.05**, 80×12 **6.94/6.91** ms contro Clarabel 0.25/0.25, 0.56/0.54, 2.55/2.60; guardie 945/0. |
| 2026-11-12 | **Tabella canonica rilanciata** con `tools/bench_repeat.py --runs 15` (obiettivi identici in tutte e 15) e **tabella mista** con `bench/pexp_bench.py --runs 21` — il generatore misto ora sta nel repo (`bench/pexp_bench.c`), non in una directory gitignorata: 20×4 **0.59**, 40×8 **1.37**, 80×12 **3.73** ms contro Clarabel 0.29 / 0.63 / 2.72. Corretti due artefatti del harness: `"%.4f"` quantizzava il tempo Primal a 0.1 ms (lp_50x25: 156 µs stampati come 0.0002) e `conic_bench`/`sdp_sweep` cronometravano a freddo la prima solve (socp_40 134 → **88 µs** con la warm-up). Le colonne aggiornate stanno nel `README.md`; §2 resta la fotografia del 2026-10-03. |
| 2026-11-13 | **Matrice SOC/EXP/misto contro Clarabel** (`bench/pexp_matrix.*`, §3-ter): misto 3.0-6.3x, solo SOC 3.3-8.4x con **153.6x** a 10 blocchi (il denso stalla a 391 iterazioni), solo EXP **39-1019x** (a 80 blocchi il nativo non converge e partono 15 round di tagli). Nessuna patch al solver; il confronto **non** entra nel README finche' il divario non e' ridotto (bug aperto nel vault). |
