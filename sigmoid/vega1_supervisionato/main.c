#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../../core/neuron.h"

// finzione di apprendimento supervisionato
void train_supervised(Neuron *n, double *inputs, double target, double learning_rate) {
    double output = feedforward(n, inputs);
    double error = target - output;
    double delta = error * sigmoid_derivative(output);

    for (int i = 0; i < n->num_inputs; i++) {
        n->weights[i] += inputs[i] * delta * learning_rate;
    }
    n->bias += delta * learning_rate;
}

int main() {
    srand(time(NULL));

    // VEGA1 con 3 sensori
    Neuron *vega1 = create_neuron(3);

    // due segnali da distinguere
    double segnale_A[3] = {0.9, 0.8, 0.1};
    double segnale_B[3] = {0.1, 0.2, 0.9};

    double learning_rate = 0.5;

    printf("Caos iniziale!");
    printf("Segnale A -> vogliamo 1.0 -> %f\n", feedforward(vega1, segnale_A));
    printf("Segnale B -> vogliamo 0.0 -> %f\n\n", feedforward(vega1, segnale_B));

    // addestramento (alternimao i due segnali per 2000 epoche)
    for (int epoca = 1; epoca <= 2000; epoca++) {
        train_supervised(vega1, segnale_A, 1.0, learning_rate);
        train_supervised(vega1, segnale_B, 0.0, learning_rate);

        if(epoca % 500 == 0) {
            printf("Epoca %d | A: %.2f%% | B: %.2f%%\n",
                epoca,
                feedforward(vega1, segnale_A) * 100,
                feedforward(vega1, segnale_B) * 100  
            );
        }
    }

    double test_nuovo[3] = {0.85, 0.75, 0.15};
    printf("Test a sorpresa!");
    printf("Segnale simile ad A -> %.2f%%\n", feedforward(vega1, test_nuovo) * 100);

    // pulizia RAM
    free_neuron(vega1);
    return 0;
}