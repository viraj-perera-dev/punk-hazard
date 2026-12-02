#include <stdlib.h>
#include <math.h>
#include "neuron.h"

// costruttore
Neuron* create_neuron(int num_inputs){
    // alloca memoria RAM per il neurone
    Neuron *n = (Neuron*)malloc(sizeof(Neuron));
    n->num_inputs = num_inputs;
    //alloca array dinamico per i pesi in base all'input
    n->weights = (double*)malloc(num_inputs * sizeof(double));
    // assegniamo pesi e bias casuali tra -1 e 1
    for(int i = 0; i < num_inputs; i++) {
        n->weights[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    };
    n->bias = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    return n;
}

// Libera tutta la memoria RAM occupata
void free_neuron(Neuron *n) {
    free(n->weights);
    free(n);
}


// schiaccia qualsiasi numero tra 0.0 e 1.0
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_derivative(double output) {
    return output * (1.0 - output);
}

double feedforward(Neuron *n, double *inputs) {
    double sum = n->bias;
    for (int i = 0; i < n->num_inputs; i++) {
        sum += inputs[i] * n->weights[i];
    }
    return sigmoid(sum);
}