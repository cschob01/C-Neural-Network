#include "NeuralNetwork.hpp"

// Helpers
static std::string readSection(std::istream& in, const std::string& label);
static Activation getActivationByName(const std::string name);
static Loss getLossByName(const std::string name);

template <typename T>
static std::vector<T*> cloneAll(const std::vector<T*>& source);

template <typename T>
static void deleteAll(std::vector<T*>& items);

// Simple Constructor
NeuralNetwork::NeuralNetwork(std::vector<uint> topology, Scalar learningRate)
{
    initialize(topology, ID, ID, MSE, learningRate);
}

// Complex
NeuralNetwork::NeuralNetwork(std::vector<uint> topology,
                             Activation hiddenActivation,
                             Activation outputActivation,
                             Loss loss,
                             Scalar learningRate)
{  
    initialize(topology, hiddenActivation, outputActivation, loss, learningRate);
}

// Load pre-trained Neural Network
NeuralNetwork::NeuralNetwork(std::string filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open " + filename);

    std::istringstream sizes(readSection(file, "Topology:"));
    int size;
    std::vector<uint> topology;
    while (sizes >> size) topology.push_back(size);

    if (!sizes.eof() || topology.empty())
        throw std::runtime_error("Invalid topology in " + filename);

    std::string hiddenName   = readSection(file, "Hidden Activation Function:");
    std::string outputName   = readSection(file, "Output Activation Function:");
    std::string lossName     = readSection(file, "Loss Function:");

    Activation hiddenActivation = getActivationByName(hiddenName);
    Activation outputActivation = getActivationByName(outputName);
    Loss loss = getLossByName(lossName);

    std::istringstream rateStream(readSection(file, "Learning Rate:"));
    Scalar learningRate;
    if (!(rateStream >> learningRate))
        throw std::runtime_error("Invalid learning rate in " + filename);

    initialize(topology, hiddenActivation, outputActivation, loss, learningRate);

    // Setting weights
    readSection(file, "Weights:"); // Positions FILE pointer

    for (auto& w : weights) {
        if (!file.read(reinterpret_cast<char*>(w->data()),
                    w->size() * sizeof(Scalar)))
            throw std::runtime_error("Truncated weights in " + filename);
    }

    if (file.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("Unexpected extra data in " + filename);
}

// Copy constructor
NeuralNetwork::NeuralNetwork(const NeuralNetwork& other)
    : neuronLayers(cloneAll(other.neuronLayers)),
      cacheLayers(cloneAll(other.cacheLayers)),
      deltas(cloneAll(other.deltas)),
      weights(cloneAll(other.weights)),
      learningRate(other.learningRate),
      topology(other.topology),
      hiddenActivation(other.hiddenActivation),
      outputActivation(other.outputActivation),
      loss(other.loss) {}

// Copy constructor
NeuralNetwork& NeuralNetwork::operator=(NeuralNetwork other) {
    std::swap(neuronLayers, other.neuronLayers);
    std::swap(cacheLayers, other.cacheLayers);
    std::swap(deltas, other.deltas);
    std::swap(weights, other.weights);
    std::swap(learningRate, other.learningRate);
    std::swap(topology, other.topology);
    std::swap(hiddenActivation, other.hiddenActivation);
    std::swap(outputActivation, other.outputActivation);
    std::swap(loss, other.loss);
    return *this;  // the old data is freed when "other" is destroyed
}

// Destructor
NeuralNetwork::~NeuralNetwork() {
    deleteAll(neuronLayers);
    deleteAll(cacheLayers);
    deleteAll(deltas);
    deleteAll(weights);
}

void NeuralNetwork::initialize(std::vector<uint> topology,
                               Activation hiddenActivation,
                               Activation outputActivation,
                               Loss loss,
                               Scalar learningRate)
{
    this->topology = topology;
    this->learningRate = learningRate;

    // Setting activation functions + derivatives
    this->hiddenActivation = hiddenActivation;
    this->outputActivation = outputActivation;

    // Setting loss function + derivative
    this->loss = loss;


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
    (*deltas.back()) = (-loss.derivative(output, *neuronLayers.back()))
                       .cwiseProduct(cacheLayers.back()->unaryExpr(outputActivation.derivative));

    // error calculation of hidden layers is different
    // we will begin by the last hidden layer
    // and we will continue till the first hidden layer
    for (uint i = topology.size() - 2; i > 0; i--) {
        (*deltas[i]) = ((*deltas[i + 1]) * (weights[i]->transpose()))
                       .cwiseProduct(cacheLayers[i]->unaryExpr(hiddenActivation.derivative));
    }
}

void NeuralNetwork::updateWeights()
{
    // topology.size()-1 = weights.size()
    for (uint i = 0; i < topology.size() - 1; i++) {

        // in this loop we are iterating over the different layers (from first hidden to output layer)
        // if this layer is the output layer, there is no bias neuron there, number of neurons specified = number of cols
        // if this layer not the output layer, there is a bias neuron and number of neurons specified = number of cols -1
        if (i != topology.size() - 2) {
            for (uint c = 0; c < weights[i]->cols() - 1; c++) {
                for (uint r = 0; r < weights[i]->rows(); r++) {
                    weights[i]->coeffRef(r, c) += learningRate * 
                                                  deltas[i + 1]->coeffRef(c) * 
                                                  neuronLayers[i]->coeffRef(r);
                }
            }
        }
        else {
            for (uint c = 0; c < weights[i]->cols(); c++) {
                for (uint r = 0; r < weights[i]->rows(); r++) {
                    weights[i]->coeffRef(r, c) += learningRate * 
                                                  deltas[i + 1]->coeffRef(c) * 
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
        std::cout << std::fixed << std::setprecision(8)
                  << "Loss result : "
                  << loss.function(*output_data[i], *neuronLayers.back())
                  << std::endl;
    }
}

std::vector<RowVector> NeuralNetwork::predict(const std::vector<RowVector*>& input_data)
{
    std::vector<RowVector> y_hat;
    y_hat.reserve(input_data.size());

    for (RowVector* input : input_data) {
        propagateForward(*input);
        y_hat.push_back(*neuronLayers.back());
    }
    return y_hat;
}

bool NeuralNetwork::store(std::string filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file) return false;

    file << "--------------------------\n"
         << "     [Neural Network]\n"
         << "--------------------------\n\n";

    file << "Topology:\n";
    for (std::size_t i = 0; i < topology.size(); i++)
        file << (i ? " " : "") << topology[i];
    file << "\n\n";

    file << "Hidden Activation Function:\n" << hiddenActivation.name << "\n\n"
         << "Output Activation Function:\n" << outputActivation.name << "\n\n"
         << "Loss Function:\n" << loss.name << "\n\n"
         << "Learning Rate:\n" << learningRate << "\n\n";

    file << "-----------\nWeights:\n-----------\n";
    for (const auto& w : weights){
        file.write(reinterpret_cast<const char*>(w->data()), w->size() * sizeof(Scalar));
    }

    file.flush();
    return file.good();
}

const Activation NeuralNetwork::TANH = {
    "TANH",
    [](Scalar x) { return std::tanh(x); },
    [](Scalar x) {
        Scalar t = std::tanh(x);
        return 1.0f - t * t;
    }
};

const Activation NeuralNetwork::SIGMOID = {
    "SIGMOID",
    [](Scalar x) { return 1.0f / (1.0f + std::exp(-x)); },
    [](Scalar x) {
        Scalar s = 1.0f / (1.0f + std::exp(-x));
        return s * (1.0f - s);
    }
};

const Activation NeuralNetwork::RELU = {
    "RELU",
    [](Scalar x) { return std::max(Scalar(0), x); },
    [](Scalar x) { return x > 0 ? 1.0f : 0.0f; }
};

const Activation NeuralNetwork::ID = {
    "ID",
    [](Scalar x) { return x; },
    [](Scalar x) { return 1.0f; }
};

const Loss NeuralNetwork::HSE = {
    "HSE",
    [](RowVector& target, RowVector& prediction) {
        return 0.5f * (target - prediction).squaredNorm();
    },
    [](RowVector& target, RowVector& prediction) {
        return prediction - target;
    }
};

const Loss NeuralNetwork::MSE = {
    "MSE",
    [](RowVector& target, RowVector& prediction) {
        return (target - prediction).squaredNorm() / target.size();
    },
    [](RowVector& target, RowVector& prediction) {
        return (2.0f / target.size()) * (prediction - target);
    }
};

const Loss NeuralNetwork::MAE = {
    "MAE",
    [](RowVector& target, RowVector& prediction) {
        return (target - prediction).cwiseAbs().mean();
    },
    [](RowVector& target, RowVector& prediction) {
        return (prediction - target).unaryExpr(
            [](Scalar x) {
                return (x > 0) ? 1.0f : (x < 0) ? -1.0f : 0.0f;
            }
        ) / target.size();
    }
};

const Loss NeuralNetwork::BCE = {
    "BCE",
    [](RowVector& target, RowVector& prediction) {
        const Scalar eps = 1e-7f;
        RowVector p = prediction.array().max(eps).min(1.0f - eps);
        return -(target.array() * p.array().log() +
                 (1.0f - target.array()) *
                 (1.0f - p.array()).log()).mean();
    },
    [](RowVector& target, RowVector& prediction) {
        const Scalar eps = 1e-7f;
        RowVector p = prediction.array().max(eps).min(1.0f - eps);
        return ((p - target).array() /
                (p.array() * (1.0f - p.array()))).matrix()
                / target.size();
    }
};

static std::string readSection(std::istream& in, const std::string& label) {
    std::string line;
    while (std::getline(in, line)) {
        if (line == label && std::getline(in, line))
            return line;
    }
    throw std::runtime_error("Missing section: " + label);
}

static Activation getActivationByName(std::string name) {
    if (name == NeuralNetwork::TANH.name) return NeuralNetwork::TANH;
    if (name == NeuralNetwork::SIGMOID.name) return NeuralNetwork::SIGMOID;
    if (name == NeuralNetwork::RELU.name) return NeuralNetwork::RELU;
    if (name == NeuralNetwork::ID.name) return NeuralNetwork::ID;

    throw std::runtime_error("Unrecognized activation name: " + name);
}

static Loss getLossByName(std::string name) {
    if (name == NeuralNetwork::HSE.name) return NeuralNetwork::HSE;
    if (name == NeuralNetwork::MSE.name) return NeuralNetwork::MSE;
    if (name == NeuralNetwork::MAE.name) return NeuralNetwork::MAE;
    if (name == NeuralNetwork::BCE.name) return NeuralNetwork::BCE;

    throw std::runtime_error("Unrecognized loss name: " + name);
}

template <typename T>
static std::vector<T*> cloneAll(const std::vector<T*>& source) {
    std::vector<T*> copy;
    copy.reserve(source.size());
    for (const T* item : source)
        copy.push_back(new T(*item));
    return copy;
}

template <typename T>
static void deleteAll(std::vector<T*>& items) {
    for (T* item : items)
        delete item;
    items.clear();
}
