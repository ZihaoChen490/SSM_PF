
Zihao_notes:
To do the FID:
1 I need an embedder. It looks like the embedder should be the model itself. Rather than a new pretrianed model.
 
2 

3 

4 

Update 0119:
1 What do you want to achieve, the process.
  1.1 guidance
       guidance is just guidance, useless, already added.
  1.2 refinement
  1.3 tstr_experiment


2 

3 









Updated 0115

1 Time series encoder test, a better VAE, the difference between other vae like beta-vae and the f-VAE ??(test)

2 the metric, each metric figure it out, which is good, which is bad, and why. (FID)

3 the consistent guidance and cm model, make sure it works.




We need to figure out how many modules we need:

1  Data_modules:
glunot

#first batch key ['start', 'feat_static_cat', 'item_id', 'feat_static_real', 'stats', 'past_time_feat', 'future_time_feat', 'past_observed_values', 'future_observed_values', 'past_target', 'future_target', 'past_is_pad', 'forecast_start']
features:
start, timestamp, panda.period, show the start time ofeach time step,


past_target = first_batch["past_target"].cpu().numpy()
#past target data
future_target = first_batch["future_target"].cpu().numpy()sunk time fallacy

#fure target_data
forecast_start = first_batch["forecast_start"]
batch_size = past_target.shape[0]

prior = data["past_target"][:, : -self.context_length]
context = data["past_target"][:, -self.context_length :]
context_observed = data["past_observed_values"][
    :, -self.context_length :
]


Each DataFrame in tss corresponds to one input series from the test_data.input.
The order of tss matches the order of forecasts due to the zip alignment in the evaluation logic.


#In predictor, when lead_time > 0, the prediction logic should skip the first lead_time time steps and start forecasting from the desired horizon.

2 Variety task modules:

i, forecasting, ii, generating, iii, imputation, iv guidance, v refinement, vi unconditional diffusion. vii Train Downstream Models using Synthetic Data



2.1 uber_tlc_hourly, forecasting
2.2 m4, forecasting
2.3 



3 Model modules:
1 represent modules

represnetation in a designed way:

get multiple views: bubble, wavelet, dynamic encoding, floureir transformation, the patch tokenization



2 Compress module, vq-vqe, or unet,:
code-book, simply compress and recover:

3 diffusion module, try to diffuse
Input: 
features:??
??? Time flourier transform just?
arch:  SSM

1 random noise term, the vq-vae, 


4 Present modules:


5 Processing modules:

Callback: save checkpoint



Metric:






get multiple views: bubble, wavelet, dynamic encoding, floureir transformation, the patch tokenization


Cool, help me achieve the above five different tokenization methods of my time series datasets, and then


Consistency model Summary:


1  Save the sampling steps. Rather than sample several steps to generate a original image, generate one directly with consistent constraints.
Consistent constraints, boundary conditions of f(\cdot, \epsilon) = 
use a UNET model.

2  

3












