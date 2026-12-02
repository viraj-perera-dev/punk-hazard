#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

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

// feedforward - Istinto del neurone - calcola la sua reazione
double feedforward(Neuron *n, double *inputs){
    double sum = n->bias;
    for(int i = 0; i < n->num_inputs; ++i){
        sum += inputs[i] * n->weights[i];
    };
    return sigmoid(sum);
};

// derivata della sigmoide, serve a capire quanto modificare i pesi
double sigmoid_derivative(double output){
    return output * (1.0 - output);
}

// Training - correggere i pesi in base all'errore commesso
void train(Neuron *n, double *inputs, double target, double learning_rate) {
    // vega fa il suo tentativo
    double output = feedforward(n, inputs);
    // calcoliamo l'errore
    double error = target - output;
    // calcoliamo la spinta delta per correggere i pesi
    double delta = error * sigmoid_derivative(output);
    //aggiorniamo ogni singolo peso nella RAM
    for(int i = 0; i < n->num_inputs; i++){
        n->weights[i] += inputs[i] * delta * learning_rate;
    } 
    n->bias += delta * learning_rate;
}

// int main(){
//     // inizializza il generatori di numeri
//     srand(time(NULL));

//     // neurone neonato
//     Neuron *vega = create_neuron(3);

//     //simula i dati in arrivo dai sensi
//     double sensori[3] = {0.8, 0.2, -0.5};

//     // reazione enurone senza training
//     double reazione = feedforward(vega, sensori);
//     printf("La reazione casuale del neurone è: %f\n", reazione);

//     // morte del neurone per liberare la ram
//     free(vega->weights);
//     free(vega);

//     return 0;
// }

// Vega proverà 1000 volte a rispondere 1.0

int main(){
    srand(time(NULL));
    Neuron *vega = create_neuron(3);

    double sensori[3] = {0.8, 0.2, -0.5};
    double obbiettivo = 1.0; // deve rispondere 1.0
    double learning_rate = 0.5; // velocità

    printf("Prima del training: %f\n", feedforward(vega, sensori));

    for(int epoca = 1; epoca <= 1000; epoca++) {
        train(vega, sensori, obbiettivo, learning_rate);

        if (epoca % 100 == 0) {
            printf("Epoca %d -> Reazione di Vega: %f\n", epoca, feedforward(vega, sensori));
        }
    }

    free(vega->weights);
    free(vega);
    return 0;
}

//build di perceptrone - gcc perceptrone.c -o neurone -lm