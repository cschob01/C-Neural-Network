// NeuralNetwork.hpp
// #include <eigen3/Eigen/Eigen>
#include <Eigen/Dense>
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

// use typedefs for future ease for changing data types like : float to double
typedef float Scalar;
typedef Eigen::MatrixXf Matrix;
typedef Eigen::RowVectorXf RowVector;
typedef Eigen::VectorXf ColVector;

struct Activation {
    std::string name;
    std::function<Scalar(Scalar)> function;
    std::function<Scalar(Scalar)> derivative;
};

struct Loss {
    std::string name;
    std::function<Scalar(RowVector&, RowVector&)> function;
    std::function<RowVector(RowVector&, RowVector&)> derivative;
};

// neural network implementation class
class NeuralNetwork {
public:
    ///////////////////////
    // Constructors
    ///////////////////////

    // Defaults to ID as activation function
    NeuralNetwork(std::vector<uint> topology, Scalar learningRate = Scalar(0.005));

    // Allows setting activation function for hidden and output layers
    NeuralNetwork(std::vector<uint> topology,
                  Activation hiddenActivation,
                  Activation outputActivation,
                  Loss loss,
                  Scalar learningRate = Scalar(0.005));

    // Load pre-trained Neural Network
    NeuralNetwork(std::string filename);

    // Deep copy constructors
    NeuralNetwork(const NeuralNetwork& other);
    NeuralNetwork& operator=(NeuralNetwork other);

    // Destructor
    ~NeuralNetwork();

    // Provided Activator functions
    static const Activation TANH;
    static const Activation SIGMOID;
    static const Activation RELU;
    static const Activation ID;

    // Provided Loss functions
    static const Loss HSE; // Half-squared-error
    static const Loss MSE; // Mean squared error
    static const Loss MAE; // Mean absolute error
    static const Loss BCE; // Binary cross-entropy

    ///////////////////////
    // Using Neural Network
    ///////////////////////

    // function to train the neural network give an array of data points
    // void train(std::vector<RowVector*> data);
    void train(std::vector<RowVector*> input_data, 
               std::vector<RowVector*> output_data);
    
    // Function for testing neural network's predictions. No weight updates
    // or backpropogation occur.
    std::vector<RowVector> predict(const std::vector<RowVector*>& input_data);

    bool store(std::string filename) const;

private:

    void initialize(std::vector<uint> topology,
                    Activation hiddenActivation,
                    Activation outputActivation,
                    Loss loss,
                    Scalar learningRate);
    
    // function for forward propagation of data
    void propagateForward(RowVector& input);

    // function for backward propagation of errors made by neurons
    void propagateBackward(RowVector& output);

    // function to calculate errors made by neurons in each layer
    void calcErrors(RowVector& output);

    // function to update the weights of connections
    void updateWeights();

    // storage objects for working of neural network
    /*
        use pointers when using std::vector<Class> as std::vector<Class> calls destructor of 
        Class as soon as it is pushed back! when we use pointers it can't do that, besides
        it also makes our neural network class less heavy!! It would be nice if you can use
        smart pointers instead of usual ones like this
    */
    std::vector<RowVector*> neuronLayers; // stores the different layers of out network
    std::vector<RowVector*> cacheLayers; // stores the unactivated (activation fn not yet applied) values of layers
    std::vector<RowVector*> deltas; // stores the error contribution of each neurons
    std::vector<Matrix*> weights; // the connection weights itself
    Scalar learningRate;
    std::vector<uint> topology;

    // Storing hidden layer and output layer activation functions + derivatives
    Activation hiddenActivation;
    Activation outputActivation;

    // Storing loss function + derivative
    Loss loss;

};
