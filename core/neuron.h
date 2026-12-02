#ifndef NEURON_H
#define NEURON_H

// Anatomia del neurone
typedef struct {
    int num_inputs;
    double *weights;
    double bias;
} Neuron;

// Funzioni disponibili per VEGA
Neuron* create_neuron(int num_inputs);
void free_neuron(Neuron *);
double sigmoid(double x);
double sigmoid_derivative(double output);
double feedforward(Neuron *n, double *inputs);

#endif