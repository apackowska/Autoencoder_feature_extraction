import sys
import numpy as np
import h5py
import matplotlib.pyplot as plt
import scipy.optimize as opt

# Fetch the question argument from the command line
if len(sys.argv) > 1:
    question = sys.argv[1]
else:
    # Fallback to '1' if run without arguments for easier local testing
    question = '1'

def anna_packowska_22503945_hw3(question):
    if question == '1':
        print("Running Question 1 (Autoencoder Implementation)...")
        
        # Set a random seed for reproducible results and consistent weight initialization
        np.random.seed(42)
        
        # ==========================================
        # DATA PREPROCESSING
        # ==========================================
        print("Loading and preprocessing data...")
        # Load the data using h5py (required for MATLAB v7.3+ files)
        with h5py.File('assign3_data1.mat', 'r') as f:
            raw_data = np.array(f['data'])
            # Reorder from (N, Channels, Width, Height) to (N, Height, Width, Channels)
            if raw_data.ndim == 4:
                data = np.transpose(raw_data, (0, 3, 2, 1))
            else:
                data = raw_data

        num_images = data.shape[0]

        # Select 200 random sample patches
        random_indices = np.random.choice(num_images, 200, replace=False)
        sample_rgb_patches = data[random_indices]

        # Convert to grayscale using the luminosity model
        R, G, B = data[:, :, :, 0], data[:, :, :, 1], data[:, :, :, 2]
        grayscale_data = 0.2126 * R + 0.7152 * G + 0.0722 * B

        # Remove the mean pixel intensity of EACH image from itself
        image_means = np.mean(grayscale_data, axis=(1, 2), keepdims=True)
        zero_mean_data = grayscale_data - image_means

        # Clip the data range at +/- 3 standard deviations (measured across ALL pixels)
        global_std = np.std(zero_mean_data)
        clip_min, clip_max = -3 * global_std, 3 * global_std
        clipped_data = np.clip(zero_mean_data, clip_min, clip_max)

        # Map the +/- 3 std data range to [0.1, 0.9] to prevent saturation
        normalized_0_to_1 = (clipped_data - clip_min) / (clip_max - clip_min)
        final_data = (normalized_0_to_1 * 0.8) + 0.1 

        # Grab the normalized versions of the same 200 random patches
        sample_norm_patches = final_data[random_indices]

        # Display the 200 random patches 
        plot_patches(sample_rgb_patches, "200 Random RGB Patches")
        plot_patches(sample_norm_patches, "200 Normalized Grayscale Patches", cmap='gray')


        # ==========================================
        # OPTIMAL BASELINE TRAINING & VISUALIZATION
        # ==========================================
        print("\nSetting up and training the baseline neural network...")

        N = final_data.shape[0]
        Lin = 16 * 16  # 256 input pixels
        
        # Flatten the 16x16 patches and transpose to get shape (Lin, N)
        data_in = final_data.reshape(N, Lin).T 

        # We use the optimal sparsity parameters discovered during testing
        best_beta = 1.0
        best_rho = 0.01
        
        params_baseline = {
            'Lin': Lin,
            'Lhid': 64,      
            'lambda': 5e-4,  
            'beta': best_beta,     
            'rho': best_rho       
        }

        # Initialize weights and train
        We_init = initialize_weights(Lin, params_baseline['Lhid'])
        
        result_baseline = opt.minimize(
            fun=lambda w: aeCost(w, data_in, params_baseline)[0], 
            x0=We_init,
            jac=lambda w: aeCost(w, data_in, params_baseline)[1], 
            method='L-BFGS-B',
            options={'maxiter': 1500, 'disp': True} 
        )

        We_trained = result_baseline.x
        
        # Extract W1 and visualize the optimized baseline
        W1_end = params_baseline['Lhid'] * Lin
        W1_trained = We_trained[0:W1_end].reshape(params_baseline['Lhid'], Lin)
        display_network_features(W1_trained, f"Baseline Optimal Features (Lhid=64, λ=5e-4, β={best_beta}, ρ={best_rho})")


        # ==========================================
        # EXPERIMENTING WITH CAPACITY (L_hid) AND REGULARIZATION (Lambda)
        # ==========================================
        print("\nRunning configuration experiments...")

        experiments = [
            {'Lhid': 16,  'lambda': 5e-4, 'name': 'Low Capacity Bottleneck'},
            {'Lhid': 100, 'lambda': 5e-4, 'name': 'High Capacity Bottleneck'},
            {'Lhid': 64,  'lambda': 0,    'name': 'No Regularization (λ=0)'},
            {'Lhid': 64,  'lambda': 1e-3, 'name': 'High Regularization (λ=1e-3)'}
        ]

        for exp in experiments:
            print(f"\nTraining Config: {exp['name']}...")
            current_params = {
                'Lin': Lin,
                'Lhid': exp['Lhid'],
                'lambda': exp['lambda'],
                'beta': best_beta,
                'rho': best_rho
            }
            
            We_init_exp = initialize_weights(Lin, exp['Lhid'])
            
            result_exp = opt.minimize(
                fun=lambda w: aeCost(w, data_in, current_params)[0], 
                x0=We_init_exp,
                jac=lambda w: aeCost(w, data_in, current_params)[1], 
                method='L-BFGS-B',
                options={'maxiter': 1500, 'disp': False} 
            )
            
            W1_end_exp = exp['Lhid'] * Lin
            W1_trained_exp = result_exp.x[0:W1_end_exp].reshape(exp['Lhid'], Lin)
            display_network_features(W1_trained_exp, f"{exp['name']} | Lhid={exp['Lhid']}, λ={exp['lambda']}")

        # ==========================================
        # ADDITIONAL GRAPH: L_hid = 256 (No Bottleneck)
        # ==========================================
        print("\nStarting Bonus Experiment: 256 Neurons (No Bottleneck)...")

        params_256 = {
            'Lin': Lin,            
            'Lhid': 256,           
            'lambda': 5e-4,        
            'beta': best_beta,           
            'rho': best_rho            
        }

        We_init_256 = initialize_weights(Lin, params_256['Lhid'])

        result_256 = opt.minimize(
            fun=lambda w: aeCost(w, data_in, params_256)[0], 
            x0=We_init_256,
            jac=lambda w: aeCost(w, data_in, params_256)[1], 
            method='L-BFGS-B',
            options={'maxiter': 1500, 'disp': True} 
        )

        W1_end_256 = params_256['Lhid'] * Lin
        W1_trained_256 = result_256.x[0:W1_end_256].reshape(params_256['Lhid'], Lin)
        display_network_features(W1_trained_256, f"No Bottleneck (Overcomplete) | Lhid=256")
        
        print("\nQuestion 1 execution complete.")

    elif question == '2':
        # Question 2 is handled externally via Jupyter Notebooks
        print("Question 2 requires running the provided Jupyter Notebooks (Convolutional_Networks.ipynb, PyTorch.ipynb, or TensorFlow.ipynb) and outputting the results to PDF.")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def plot_patches(patches, title, cmap=None):
    """Displays a grid of image patches."""
    fig, axes = plt.subplots(10, 20, figsize=(15, 8))
    fig.suptitle(title, fontsize=16)
    for i, ax in enumerate(axes.flat):
        if cmap:
            ax.imshow(patches[i], cmap=cmap, vmin=0.1, vmax=0.9)
        else:
            ax.imshow(patches[i].astype(np.uint8) if patches[i].max() > 1 else patches[i])
        ax.axis('off')
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.show()

def initialize_weights(Lin, Lhid):
    """Initializes weights randomly from a uniform distribution."""
    wo_1 = np.sqrt(6.0 / (Lin + Lhid))
    W1 = np.random.uniform(-wo_1, wo_1, (Lhid, Lin))
    b1 = np.zeros((Lhid, 1))

    wo_2 = np.sqrt(6.0 / (Lhid + Lin))
    W2 = np.random.uniform(-wo_2, wo_2, (Lin, Lhid))
    b2 = np.zeros((Lin, 1))

    return np.concatenate((W1.flatten(), W2.flatten(), b1.flatten(), b2.flatten()))

def sigmoid(z):
    """Computes the sigmoid activation function."""
    return 1.0 / (1.0 + np.exp(-z))

def aeCost(We, data, params):
    """Calculates the cost J and its partial derivatives Jgrad for the Autoencoder."""
    Lin, Lhid = params['Lin'], params['Lhid']
    lam, beta, rho = params['lambda'], params['beta'], params['rho']
    N = data.shape[1]

    # Unroll weights
    W1_end = Lhid * Lin
    W2_end = W1_end + (Lin * Lhid)
    b1_end = W2_end + Lhid
    
    W1 = We[0:W1_end].reshape(Lhid, Lin)
    W2 = We[W1_end:W2_end].reshape(Lin, Lhid)
    b1 = We[W2_end:b1_end].reshape(Lhid, 1)
    b2 = We[b1_end:].reshape(Lin, 1)

    # Forward Pass
    z2 = np.dot(W1, data) + b1
    a2 = sigmoid(z2) 
    z3 = np.dot(W2, a2) + b2
    a3 = sigmoid(z3) 

    # Cost Calculation
    mse_term = (1.0 / (2 * N)) * np.sum((data - a3) ** 2) 
    reg_term = (lam / 2.0) * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
    
    rho_hat = np.mean(a2, axis=1, keepdims=True) 
    eps = 1e-10 
    kl_divergence = rho * np.log(rho / (rho_hat + eps)) + (1 - rho) * np.log((1 - rho) / (1 - rho_hat + eps))
    sparsity_term = beta * np.sum(kl_divergence)

    J = mse_term + reg_term + sparsity_term

    # Backward Pass
    delta3 = -(data - a3) * (a3 * (1 - a3)) 
    sparsity_grad = beta * (-(rho / (rho_hat + eps)) + ((1 - rho) / (1 - rho_hat + eps)))
    delta2 = (np.dot(W2.T, delta3) + sparsity_grad) * (a2 * (1 - a2))

    W2_grad = (1.0 / N) * np.dot(delta3, a2.T) + lam * W2
    b2_grad = (1.0 / N) * np.sum(delta3, axis=1, keepdims=True)
    W1_grad = (1.0 / N) * np.dot(delta2, data.T) + lam * W1
    b1_grad = (1.0 / N) * np.sum(delta2, axis=1, keepdims=True)

    Jgrad = np.concatenate((W1_grad.flatten(), W2_grad.flatten(), b1_grad.flatten(), b2_grad.flatten()))
    return J, Jgrad

def display_network_features(W, title):
    """Displays the first layer connection weights as image grids."""
    num_features = W.shape[0]
    grid_size = int(np.ceil(np.sqrt(num_features))) 
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    fig.suptitle(title, fontsize=16)
    
    for i, ax in enumerate(axes.flat):
        if i < num_features:
            feature_image = W[i, :].reshape(16, 16)
            ax.imshow(feature_image, cmap='gray')
        ax.axis('off')
        
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    plt.show()

# Execution entry point
anna_packowska_22503945_hw3(question)
