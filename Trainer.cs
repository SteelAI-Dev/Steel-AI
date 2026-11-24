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

			Random rng = seed.HasValue ? new Random(seed.Value) : new Random();

			// The order we visit samples in. Shuffling this list (not the data)
			// keeps each input lined up with its target.
			int[] order = new int[inputs.Length];
			for (int i = 0; i < order.Length; i++) order[i] = i;

			double averageLoss = 0.0;

			for (int epoch = 1; epoch <= epochs; epoch++)
			{
				if (shuffle)
				{
					// Fisher-Yates shuffle
					for (int i = order.Length - 1; i > 0; i--)
					{
						int j = rng.Next(i + 1);
						(order[i], order[j]) = (order[j], order[i]);
					}
				}

				double totalLoss = 0.0;

				foreach (int idx in order)
				{
					double[] predictions = Algorithm.ForwardPropagation(network.Layers, inputs[idx]);
					totalLoss += SquaredError(predictions, targets[idx]);
					Algorithm.CalculateGradients(network.Layers, targets[idx]);
					Algorithm.UpdateParameters(network.Layers, learningRate);
				}

				averageLoss = totalLoss / inputs.Length;
				onEpochEnd?.Invoke(epoch, averageLoss);
			}

			return averageLoss;
		}

		/// <summary>
		/// Adds up the squared error across EVERY output neuron, not just the first.
		/// XOR has 1 output, digits have 10, and this works for both.
		/// </summary>
		private static double SquaredError(double[] predictions, double[] targets)
		{
			double sum = 0.0;
			for (int i = 0; i < predictions.Length; i++)
			{
				double error = targets[i] - predictions[i];
				sum += error * error;
			}
			return sum;
		}
	}
}