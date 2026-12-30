// main.cpp

#include <fstream>
#include <string>
#include <sstream>

#include "NeuralNetwork.hpp"

void genData(std::string filename);
bool ReadCSV(std::string filename, std::vector<RowVector*>& data);
void TestUser(NeuralNetwork n, int input_size);


typedef std::vector<RowVector*> data;
int main()
{

    const int input_size = 30;

    NeuralNetwork n({ input_size, 10, 1 }, // Topology
                    NeuralNetwork::RELU, // HiddenActivation
                    NeuralNetwork::SIGMOID, // OutputActivation
                    NeuralNetwork::MSE,
                    Scalar(.01)); // Learning rate
    data in_dat, out_dat;
    // genData("test");
    if (!ReadCSV("rand_input.txt", in_dat) || 
        !ReadCSV("rand_output.txt", out_dat)){
            std::cout << "ERROR in oreading CSVs\n";
            return EXIT_FAILURE;
    }
    n.train(in_dat, out_dat);
    n.store("NeuralNetwork.txt");

    TestUser(n, input_size);

    return 0;
}

void TestUser(NeuralNetwork n, int input_size){

    std::string line;
    while (true)
    {
        std::cout << "Enter " << input_size << " numbers (or q to quit): ";
        if (!std::getline(std::cin, line) || line == "q") break;

        std::stringstream ss(line);
        std::vector<Scalar> values;
        Scalar value;
        while (ss >> value) values.push_back(value);

        if (!ss.eof() || values.size() != input_size) {
            std::cout << "Please enter exactly " << input_size
                      << " numbers separated by spaces.\n";
            continue;
        }

        RowVector input(input_size);
        for (int i = 0; i < input_size; i++) input(i) = values[i];

        std::vector<RowVector> result = n.predict({ &input });
        std::cout << "Prediction: " << result[0] << std::endl;
    }

}

void genData(std::string filename)
{
    std::ofstream file1(filename + "-in.txt");
    std::ofstream file2(filename + "-out.txt");
    for (uint r = 0; r < 1000; r++) {
        Scalar x = rand() / Scalar(RAND_MAX);
        Scalar y = rand() / Scalar(RAND_MAX);
        file1 << x << ", " << y << std::endl;
        file2 << 2 * x + 10 + y << std::endl;
    }
    file1.close();
    file2.close();
}

bool ReadCSV(std::string filename, std::vector<RowVector*>& data)
{
    data.clear();
    std::ifstream file(filename);

    if (!file.is_open()) return false;

    std::string line, word;

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::vector<Scalar> parsed_vec;

        while (std::getline(ss, word, ',')) {
            parsed_vec.push_back(std::stof(word));
        }

        RowVector* row = new RowVector(parsed_vec.size());

        for (uint i = 0; i < parsed_vec.size(); i++) {
            row->coeffRef(i) = parsed_vec[i];
        }

        data.push_back(row);
    }

    return true;
}


