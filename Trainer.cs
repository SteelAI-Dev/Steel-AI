using System;

namespace Steel_AI
{
    /// <summary>
    /// The one training loop for every Steel AI network.
    /// XOR and digits both call Trainer.Train, so a fix or upgrade
    /// here helps every model at once.
    /// </summary>
    internal static class Trainer
    {
        /// <summary>
        /// Trains the network for a number of passes (epochs) over the data.
        /// </summary>
        public static double Train(
            NeuralNetwork network,
            double[][] inputs,
            double[][] targets,
            int epochs,
            double learningRate,
            bool shuffle = false,
            int? seed = null,
            Action<int, double>? onEpochEnd = null)
        {
            if (inputs.Length == 0)
                throw new ArgumentException("No training samples were given.", nameof(inputs));

            if (inputs.Length != targets.Length)
                throw new ArgumentException(
                    $"There are {inputs.Length} inputs but {targets.Length} targets.",
                    nameof(targets));

            double averageLoss = 0.0;

            for (int epoch = 0; epoch < epochs; epoch++)
            {
                double totalLoss = 0.0;

                for (int i = 0; i < inputs.Length; i++)
                {
                    double[] predictions =
                        Algorithm.ForwardPropagation(network.Layers, inputs[i]);

                    Algorithm.CalculateGradients(network.Layers, targets[i]);

                    Algorithm.UpdateParameters(network.Layers, learningRate);

                    for (int output = 0; output < predictions.Length; output++)
                    {
                        double difference = targets[i][output] - predictions[output];
                        totalLoss += difference * difference;
                    }
                }

                averageLoss = totalLoss / inputs.Length;
                onEpochEnd?.Invoke(epoch + 1, averageLoss);
            }
            return averageLoss;
        }
    }
}