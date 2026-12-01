<<<<<<< HEAD
using System;
=======
<<<<<<< HEAD
﻿using System;
>>>>>>> 7d300ee3fa08573161a8669ab3b0e35677ee1b48
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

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
		/// Returns the average loss of the last epoch.
		/// </summary>
		/// <param name="network">The network to train. Its weights change in place.</param>
		/// <param name="inputs">One array of inputs per sample.</param>
		/// <param name="targets">One array of expected outputs per sample.</param>
		/// <param name="epochs">How many full passes over the data.</param>
		/// <param name="learningRate">How big each weight step is.</param>
		/// <param name="shuffle">Mix up the sample order each epoch (good for big datasets).</param>
		/// <param name="seed">Fixes the shuffle so runs are repeatable. Leave null for a random order.</param>
		/// <param name="onEpochEnd">Optional. Called after each epoch with (epoch number, average loss).</param>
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
				throw new ArgumentException($"There are {inputs.Length} inputs but {targets.Length} targets. Every input needs a target.");

        public static void Train(NeuralNetwork network, double[][] trainingData, double[][] expectedOutputs, int epochs, double learningRate)
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                double totalError = 0;
                for (int i = 0; i < trainingData.Length; i++)
                {
                    double[] predictions = Algorithm.ForwardPropagation(network.Layers, trainingData[i]);
                    double error = expectedOutputs[i][0] - predictions[0];
                    totalError += error * error;
                    Algorithm.CalculateGradients(network.Layers, expectedOutputs[i]);
                    Algorithm.UpdateParameters(network.Layers, learningRate);
                }
                if ((epoch + 1) % 4000 == 0)
                {
                    Console.WriteLine($"Epoch {epoch + 1}/{epochs} - Loss: {totalError:F6}");
                }
            }
        }
    }
<<<<<<< HEAD
}
=======
}
=======
﻿using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Steel_AI.NetworkDefinition;

			return averageLoss;
		}

        public void Train(NeuralNetwork network, double[][] trainingData, double[][] expectedOutputs, int epochs, double learningRate)
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                double totalError = 0;
                for (int i = 0; i < trainingData.Length; i++)
                {
                    double[] predictions = _algorithm.ForwardPropagation(network.Layers, trainingData[i]);
                    double error = expectedOutputs[i][0] - predictions[0];
                    totalError += error * error;
                    _algorithm.CalculateGradients(network.Layers, expectedOutputs[i]);
                    _algorithm.UpdateParameters(network.Layers, learningRate);
                }
                if ((epoch + 1) % 4000 == 0)
                {
                    Console.WriteLine($"Epoch {epoch + 1}/{epochs} - Loss: {totalError:F6}");
                }
            }
        }
    }
}
>>>>>>> 1b95665ba952f6eb8348ecf72043c8f47e4ba872
>>>>>>> 7d300ee3fa08573161a8669ab3b0e35677ee1b48
