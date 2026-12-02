# punk-hazard

Progetto di apprendimento personale: capire **come funziona l'AI alla base** costruendo da zero, in C puro, un singolo neurone artificiale (chiamato **VEGA**) e provando tre modi diversi di insegnargli qualcosa.

Niente framework, niente librerie di machine learning, niente GPU: solo `malloc`, un ciclo `for` e un po' di matematica. L'obiettivo non è la performance, ma vedere con i propri occhi cosa succede dentro un modello quando "impara".

> Il codice è scritto per essere letto e rotto, non per essere usato in produzione.

## Cos'è VEGA

VEGA è un neurone con `n` ingressi (i "sensori"). Ogni ingresso ha un **peso**, più un **bias**. Il neurone:

1. moltiplica ogni ingresso per il suo peso e somma tutto, aggiungendo il bias;
2. fa passare il risultato nella **sigmoide**, che lo schiaccia in un valore tra 0 e 1.

```
output = sigmoid( w1*x1 + w2*x2 + ... + wn*xn + bias )
```

All'inizio pesi e bias sono casuali tra -1 e 1, quindi la reazione del neurone è puro caos. **Imparare** significa spostare pesi e bias finché l'output diventa quello che vogliamo.

## Struttura del repository

```
punk-hazard/
├── core/
│   ├── neuron.h                          struct Neuron e API pubblica
│   └── neuron.c                          creazione, sigmoide, feedforward
├── sigmoid/
│   ├── vega1_supervisionato/main.c       apprendimento supervisionato
│   ├── vega2_rinforzo/main.c             apprendimento per rinforzo
│   └── vega3_non_supervisionato/main.c   (da scrivere)
└── perceptrone.c                         primo prototipo, tutto in un file
```

### `core/` - il neurone

| Funzione | Cosa fa |
|---|---|
| `create_neuron(n)` | alloca il neurone e i suoi `n` pesi, inizializzati a caso in [-1, 1] |
| `free_neuron(n)` | libera la memoria (pesi + struct) |
| `feedforward(n, inputs)` | calcola la reazione del neurone a un input |
| `sigmoid(x)` | `1 / (1 + e^-x)`, schiaccia ogni numero in (0, 1) |
| `sigmoid_derivative(output)` | `output * (1 - output)`, serve a capire quanto correggere |

## I tre esperimenti

### Vega 1 - apprendimento supervisionato

Due segnali, `A = {0.9, 0.8, 0.1}` e `B = {0.1, 0.2, 0.9}`. Noi conosciamo la risposta giusta (A -> 1.0, B -> 0.0) e la diciamo al neurone a ogni passo.

Per ogni esempio:

```
error = target - output
delta = error * sigmoid_derivative(output)
peso += input * delta * learning_rate
bias += delta * learning_rate
```

È la **regola delta**, il mattone più semplice della backpropagation: l'errore dice *quanto* sbagli, la derivata della sigmoide dice *quanto il neurone è sensibile* in quel punto, il learning rate dice *quanto fidarsi* della correzione.

A fine training il programma prova anche un segnale mai visto (`{0.85, 0.75, 0.15}`, simile ad A) per vedere se il neurone **generalizza**.

### Vega 2 - apprendimento per rinforzo

Qui **non** diciamo al neurone la risposta giusta. Il neurone interpreta l'output come una probabilità di "agire" e poi:

1. **sceglie** un'azione a caso con quella probabilità (`choose_action`): è l'esplorazione;
2. riceve un **reward** (+1 se l'azione era quella desiderata, -1 altrimenti);
3. aggiorna i pesi con `gradient = (azione - probabilità) * reward`.

Se l'azione ha portato un premio, il neurone la rende più probabile; se ha portato una punizione, la rende meno probabile. Impara per tentativi ed errori, ed è l'idea di fondo (in versione minuscola) del policy gradient / REINFORCE.

Differenza chiave con Vega 1: lì l'errore è `target - output` ed è sempre informativo; qui il segnale è solo "bene/male" e arriva dopo un'azione casuale, quindi la convergenza è più rumorosa e lenta (per questo il `learning_rate` è 0.1 e i tentativi sono 3000).

### Vega 3 - apprendimento non supervisionato

Cartella pronta, `main.c` ancora vuoto. Idea: nessun target e nessun reward, il neurone deve trovare da solo una struttura nei dati.

### `perceptrone.c` - il prototipo

Il primo esperimento: un neurone, un solo input fisso, 1000 epoche per fargli rispondere 1.0. È rimasto come testimonianza del punto di partenza prima di separare il codice in `core/`. Non compila da solo (manca l'`#include` di `neuron.h` e le definizioni duplicate sono state spostate in `core/`), quindi non fa parte dei comandi di build qui sotto.

## Compilare ed eseguire

Serve solo un compilatore C (`gcc` o `clang`). Il flag `-lm` collega la libreria matematica (serve per `exp`).

```bash
# Vega 1
gcc core/neuron.c sigmoid/vega1_supervisionato/main.c -o vega1 -lm
./vega1

# Vega 2
gcc core/neuron.c sigmoid/vega2_rinforzo/main.c -o vega2 -lm
./vega2

# Vega 3 (quando sarà scritto)
gcc core/neuron.c sigmoid/vega3_non_supervisionato/main.c -o vega3 -lm
```

I pesi iniziali dipendono da `srand(time(NULL))`, quindi ogni esecuzione parte da un neurone diverso: lancia lo stesso programma più volte e confronta i risultati.

## Concetti da portarsi a casa

- **Peso e bias**: le uniche "conoscenze" del neurone. Imparare = modificarli.
- **Sigmoide**: introduce la non linearità e trasforma la somma in un valore interpretabile come probabilità.
- **Feedforward**: la fase in cui il neurone *reagisce*; **training**: la fase in cui *si corregge*.
- **Learning rate**: troppo alto e il neurone oscilla, troppo basso e non impara mai.
- **Epoca**: un passaggio completo sui dati di addestramento.
- **Supervisionato vs rinforzo vs non supervisionato**: cambia *che tipo di feedback* riceve il modello, non la struttura del neurone.

## Limiti (voluti)

- Un solo neurone: sa separare solo problemi **linearmente separabili** (non può imparare lo XOR). Il passo successivo naturale è collegare più neuroni in strati.
- Dataset minuscoli (due segnali) e nessuna divisione train/test.
- Nessuna gestione degli errori su `malloc`.

## Prossimi passi

- [ ] Scrivere Vega 3 (non supervisionato)
- [ ] Provare lo XOR e vedere il neurone fallire
- [ ] Aggiungere uno strato nascosto e la backpropagation completa
- [ ] Confrontare sigmoide con altre funzioni di attivazione
