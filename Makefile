
CXX = g++
CXXFLAGS = -std=c++14 -Wall
EIGEN_INCLUDE = -I"$(shell brew --prefix eigen)/include/eigen3"

TARGET = a.out
SOURCES = main.cpp NeuralNetwork.cpp

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(CXX) $(CXXFLAGS) $(EIGEN_INCLUDE) $(SOURCES) -o $(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all clean
