#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../../core/neuron.h"


// esplorazione probabilistica
int choose_action(double probability) {
    double random_val = (double)rand() / RAND_MAX;
    if (random_val < probability) {
        return 1;
    }
    return 0;
}

// apprendimento per rinforzo
void train_reinforcement(Neuron *n, double *inputs, int action, double reward, double learning_rate) {
    double prob = feedforward(n, inputs);

    // calcola la direzione dei pesi in base al reward
    double gradient = (action - prob) * reward;

    for (int i = 0; i < n->num_inputs; i++) {
        n->weights[i] += inputs[i] * gradient * learning_rate;
    }
    n->bias += gradient * learning_rate;
}

int main() {
    srand(time(NULL));
    Neuron *vega2 = create_neuron(3);

    // l'ambiente di training premierà con 1 segnale A e con 0 il segnale B
    double segnale_A[3] = {0.9, 0.8, 0.1};
    double segnale_B[3] = {0.1, 0.2, 0.9};
    double learning_rate = 0.1;

    printf("prima del training!");
    printf("segnale A -> %.2f%%\n", feedforward(vega2, segnale_A) * 100);
    printf("segnale B -> %.2f%%\n\n", feedforward(vega2, segnale_B) * 100);

    // ciclo di prove ed errori 3000 tentativi
    for (int tentativo = 1; tentativo <= 3000; tentativo++) {

        // situazione A
        double prob_A = feedforward(vega2, segnale_A);
        int azione_A = choose_action(prob_A);
        // giudizio (A vogliamo che dia 1)
        double reward_A = (azione_A == 1) ? 1.0 : -1.0;
        train_reinforcement(vega2, segnale_A, azione_A, reward_A, learning_rate);

        // situazione B
        double prob_B = feedforward(vega2, segnale_B);
        int azione_B = choose_action(prob_B);
        // giudizio (A vogliamo che dia 0)
        double reward_B = (azione_B == 0) ? 1.0 : -1.0;
        train_reinforcement(vega2, segnale_B, azione_B, reward_B, learning_rate);

            if (tentativo % 750 == 0) {
                printf("Tentativo %d | Prob. agire su A: %.2f%% | Prob. agire su B: %.2f%%\n",
                tentativo,
                feedforward(vega2, segnale_A) * 100,
                feedforward(vega2, segnale_B) * 100
            );
        }
    }

    free_neuron(vega2);
    return 0;
}