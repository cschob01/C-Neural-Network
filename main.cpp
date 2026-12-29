// main.cpp

#include <fstream>
#include <string>
#include <sstream>

#include "NeuralNetwork.hpp"

void genData(std::string filename);
bool ReadCSV(std::string filename, std::vector<RowVector*>& data);


typedef std::vector<RowVector*> data;
int main()
{
    NeuralNetwork n({ 2, 3, 1 }, NeuralNetwork::ID, NeuralNetwork::ID, NeuralNetwork::HSE);
    data in_dat, out_dat;
    genData("test");
    if (!ReadCSV("test-in.txt", in_dat) || 
        !ReadCSV("test-out.txt", out_dat)){
            std::cout << "ERROR in oreading CSVs\n";
            return EXIT_FAILURE;
    }
    n.train(in_dat, out_dat);
    return 0;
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


