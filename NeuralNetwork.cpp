#include "NeuralNetwork.hpp"

// Simple Constructor
NeuralNetwork::NeuralNetwork(std::vector<uint> topology, Scalar learningRate)
{
    initialize(topology, ID, ID, learningRate);
}

// Complex
NeuralNetwork::NeuralNetwork(std::vector<uint> topology,
                             Activation hiddenActivation,
                             Activation outputActivation,
                             Scalar learningRate)
{  
    initialize(topology, hiddenActivation, outputActivation, learningRate);
}

void NeuralNetwork::initialize(std::vector<uint> topology,
                               Activation hiddenActivation,
                               Activation outputActivation,
                               Scalar learningRate)
{
    this->topology = topology;
    this->learningRate = learningRate;

    // Setting activation functions
    this->hiddenActivation = hiddenActivation;
    this->outputActivation = outputActivation;


    for (uint i = 0; i < topology.size(); i++) {

        // initialize neuron layers (adding bias neuraon to hidden + input)
        int layer_size = topology[i];
        if (i != topology.size() - 1) layer_size++;
        
        neuronLayers.push_back(new RowVector(layer_size));
        cacheLayers.push_back(new RowVector(layer_size));
        deltas.push_back(new RowVector(layer_size));

        // vector.back() gives the handle to recently added element
        // coeffRef gives the reference of value at that place 
        // (using this as we are using pointers here)
        if (i != topology.size() - 1) {
            neuronLayers.back()->coeffRef(topology[i]) = 1.0;
            cacheLayers.back()->coeffRef(topology[i]) = 1.0;
        }

        // initialize weights matrix
        if (i > 0) {
            if (i != topology.size() - 1) {
                weights.push_back(new Matrix(topology[i - 1] + 1, topology[i] + 1));
                weights.back()->setRandom();

                // Modify bias weights to ensure bias outputs 1 after 
                // matrix multiplication
                weights.back()->col(topology[i]).setZero();
                weights.back()->coeffRef(topology[i - 1], topology[i]) = 1.0;
            }
            else {
                weights.push_back(new Matrix(topology[i - 1] + 1, topology[i]));
                weights.back()->setRandom();
            }
        }
    }
}

void NeuralNetwork::propagateForward(RowVector& input)
{
    // set the input to input layer
    // block returns a part of the given vector or matrix
    // block takes 4 arguments : startRow, startCol, blockRows, blockCols
    neuronLayers.front()->block(0, 0, 1, neuronLayers.front()->size() - 1) = input;

    // propagate the data forward and then 
    // apply the activation function to your network
    // unaryExpr applies the given function to all elements of CURRENT_LAYER
    for (uint i = 1; i < topology.size(); i++) {

        // Store un-activated output * weight sums in cacheLayer
        (*cacheLayers[i]) = (*neuronLayers[i - 1]) * (*weights[i - 1]);
        
        // Activation function depends on layer
        std::function<Scalar(Scalar)> activationFunction = hiddenActivation.function;
        if (i == topology.size() - 1) activationFunction = outputActivation.function;

        // Store activated cacheLayer values in neuronLayer
        neuronLayers[i]->block(0, 0, 1, topology[i])
            = cacheLayers[i]->block(0, 0, 1, topology[i])
                .unaryExpr([&activationFunction](Scalar x) { return activationFunction(x); });
    }
}

void NeuralNetwork::calcErrors(RowVector& output)
{
    // calculate the errors made by neurons of last layer
    (*deltas.back()) = output - (*neuronLayers.back());

    // error calculation of hidden layers is different
    // we will begin by the last hidden layer
    // and we will continue till the first hidden layer
    for (uint i = topology.size() - 2; i > 0; i--) {
        (*deltas[i]) = (*deltas[i + 1]) * (weights[i]->transpose());
    }
}

void NeuralNetwork::updateWeights()
{
    // topology.size()-1 = weights.size()
    for (uint i = 0; i < topology.size() - 1; i++) {

        // Activation function depends on layer
        std::function<Scalar(Scalar)> activationDerivative = hiddenActivation.derivative;
        if (i == topology.size() - 2) activationDerivative = outputActivation.derivative;

        // in this loop we are iterating over the different layers (from first hidden to output layer)
        // if this layer is the output layer, there is no bias neuron there, number of neurons specified = number of cols
        // if this layer not the output layer, there is a bias neuron and number of neurons specified = number of cols -1
        if (i != topology.size() - 2) {
            for (uint c = 0; c < weights[i]->cols() - 1; c++) {
                for (uint r = 0; r < weights[i]->rows(); r++) {
                    weights[i]->coeffRef(r, c) += learningRate * 
                                                  deltas[i + 1]->coeffRef(c) * 
                                                  activationDerivative(cacheLayers[i + 1]->coeffRef(c)) * 
                                                  neuronLayers[i]->coeffRef(r);
                }
            }
        }
        else {
            for (uint c = 0; c < weights[i]->cols(); c++) {
                for (uint r = 0; r < weights[i]->rows(); r++) {
                    weights[i]->coeffRef(r, c) += learningRate * 
                                                  deltas[i + 1]->coeffRef(c) * 
                                                  activationDerivative(cacheLayers[i + 1]->coeffRef(c)) * 
                                                  neuronLayers[i]->coeffRef(r);
                }
            }
        }
    }
}

void NeuralNetwork::propagateBackward(RowVector& output)
{
    calcErrors(output);
    updateWeights();
}

void NeuralNetwork::train(std::vector<RowVector*> input_data, std::vector<RowVector*> output_data)
{
    for (uint i = 0; i < input_data.size(); i++) {
        std::cout << "Input to neural network is : " << *input_data[i] << std::endl;
        propagateForward(*input_data[i]);
        std::cout << "Expected output is : " << *output_data[i] << std::endl;
        std::cout << "Output produced is : " << *neuronLayers.back() << std::endl;
        propagateBackward(*output_data[i]);
        std::cout << "MSE : " << std::sqrt((*deltas.back()).dot((*deltas.back())) / deltas.back()->size()) << std::endl;
    }
}

const Activation NeuralNetwork::TANH = {
    [](Scalar x) { return std::tanh(x); },
    [](Scalar x) {
        Scalar t = std::tanh(x);
        return 1.0f - t * t;
    }
};

const Activation NeuralNetwork::SIGMOID = {
    [](Scalar x) { return 1.0f / (1.0f + std::exp(-x)); },
    [](Scalar x) {
        Scalar s = 1.0f / (1.0f + std::exp(-x));
        return s * (1.0f - s);
    }
};

const Activation NeuralNetwork::RELU = {
    [](Scalar x) { return std::max(Scalar(0), x); },
    [](Scalar x) { return x > 0 ? 1.0f : 0.0f; }
};

const Activation NeuralNetwork::ID = {
    [](Scalar x) { return x; },
    [](Scalar x) { return 1.0f; }
};
