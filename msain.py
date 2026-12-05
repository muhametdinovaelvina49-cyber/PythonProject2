
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np


class Neural:
    def __init__(self):

        self.weight_input_hidden = np.random.randn(784, 128) * 0.01
        self.weight_hidden_output = np.random.randn(128, 10) * 0.01

        self.bias_hidden = np.zeros((1, 128))
        self.bias_output = np.zeros((1, 10))

        self.lr = 0.1

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        # Вычитаем максимум для численной устойчивости
        x = x - np.max(x, axis=1, keepdims=True)

        exp_x = np.exp(x)

        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward_propagation(self, X):

        X = X.reshape(1, -1)

        hidden_input = X @ self.weight_input_hidden + self.bias_hidden

        hidden = self.relu(hidden_input)

        output_input = hidden @ self.weight_hidden_output + self.bias_output

        output = self.softmax(output_input)

        return X, hidden_input, hidden, output_input, output

    def one_hot_encoding(self, y_true):

        result = np.zeros(10)
        result[y_true] = 1

        return result.reshape(1, -1)

    def cross_entropy(self, y_true, output):

        eps = 1e-10

        loss = -np.sum(
            y_true * np.log(output + eps)
        )

        return loss


    def back_propagation(
            self,
            X,
            hidden_input,
            hidden,
            output,
            y_true
    ):


        delta_output = output - y_true

        grad_weight_hidden_output = hidden.T @ delta_output

        grad_bias_output = delta_output

        delta_hidden = (
            delta_output
            @ self.weight_hidden_output.T
        )

        delta_hidden *= self.relu_derivative(hidden_input)

        grad_weight_input_hidden = X.T @ delta_hidden

        grad_bias_hidden = delta_hidden


        self.weight_hidden_output -= (
            self.lr * grad_weight_hidden_output
        )

        self.bias_output -= (
            self.lr * grad_bias_output
        )

        self.weight_input_hidden -= (
            self.lr * grad_weight_input_hidden
        )

        self.bias_hidden -= (
            self.lr * grad_bias_hidden
        )



    def train_one(self, X, y_true):

        X, hidden_input, hidden, output_input, output = \
            self.forward_propagation(X)

        y_true = self.one_hot_encoding(y_true)

        loss = self.cross_entropy(y_true, output)

        self.back_propagation(
            X,
            hidden_input,
            hidden,
            output,
            y_true
        )

        prediction = np.argmax(output)

        return loss, prediction


if __name__ == "__main__":

    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    print(X_train.shape)
    print(y_train.shape)

    plt.imshow(X_train[1], cmap="gray")
    plt.show()

    nn = Neural()
    git - -version
    for epoch in range(3):

        total_loss = 0
        correct = 0

        for i in range(1000):

            loss, prediction = nn.train_one(
                X_train[i],
                y_train[i]
            )

            total_loss += loss

            if prediction == y_train[i]:
                correct += 1

        accuracy = correct / 1000

        print(
            f"Epoch {epoch + 1}: "
            f"loss = {total_loss / 1000:.4f}, "
            f"accuracy = {accuracy:.4f}"
        )
