import rosbag
import pandas as pd
import matplotlib.pyplot as plt

bag_file = "/home/controllab/.ros/my_run.bag"
model_index = 1  # pose[1] in model_states

fp_times, fp_x, fp_y, fp_z = [], [], [], []
gz_times, gz_x, gz_y, gz_z = [], [], [], []

with rosbag.Bag(bag_file) as bag:
    for topic, msg, t in bag.read_messages(topics=['/foundationpose/global_pose']):
        fp_times.append(msg.header.stamp.to_sec())
        fp_x.append(msg.pose.position.x)
        fp_y.append(msg.pose.position.y)
        fp_z.append(msg.pose.position.z)

    for topic, msg, t in bag.read_messages(topics=['/gazebo/model_states']):
        gz_times.append(t.to_sec())
        gz_x.append(msg.pose[model_index].position.x)
        gz_y.append(msg.pose[model_index].position.y)
        gz_z.append(msg.pose[model_index].position.z)

df_fp = pd.DataFrame({'time': fp_times, 'x': fp_x, 'y': fp_y, 'z': fp_z})
df_gz = pd.DataFrame({'time': gz_times, 'x': gz_x, 'y': gz_y, 'z': gz_z})

# Merge with nearest timestamp match
df_merged = pd.merge_asof(df_fp.sort_values('time'),
                          df_gz.sort_values('time'),
                          on='time',
                          suffixes=('_fp', '_gz'),
                          direction='nearest')



# --- ✅ Trim to time range where pose estimate exists ---
# Only keep rows where FP was recorded (it’s guaranteed here)
# But this is extra safety
valid_mask = (~df_merged['x_fp'].isna()) & (~df_merged['x_gz'].isna())
df_merged = df_merged[valid_mask]

# Compute error
df_merged['x_err'] = df_merged['x_fp'] - df_merged['x_gz']
df_merged['y_err'] = df_merged['y_fp'] - df_merged['y_gz'] 
df_merged['z_err'] = df_merged['z_fp'] - df_merged['z_gz'] -0.01

df_plot = df_merged[df_merged['time'] >= 740].copy()

# Plot with same y scale
plt.style.use('seaborn-darkgrid')
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

max_err = max(
    df_merged['x_err'].abs().max(),
    df_merged['y_err'].abs().max(),
    df_merged['z_err'].abs().max()
)
ylim = (-max_err, max_err)


# Plot X error
axes[0].plot(df_plot['time'].to_numpy(), df_plot['x_err'].to_numpy(), color='tab:blue', linewidth=1.5)
axes[0].set_ylabel("X Error [m]", fontsize=12)
axes[0].set_ylim(ylim)
axes[0].grid(True)
axes[0].tick_params(axis='both', labelsize=10)

# Plot Y error
axes[1].plot(df_plot['time'].to_numpy(), df_plot['y_err'].to_numpy(), color='tab:orange', linewidth=1.5)
axes[1].set_ylabel("Y Error [m]", fontsize=12)
axes[1].set_ylim(ylim)
axes[1].grid(True)
axes[1].tick_params(axis='both', labelsize=10)

# Plot Z error
axes[2].plot(df_plot['time'].to_numpy(), df_plot['z_err'].to_numpy(), color='tab:green', linewidth=1.5)
axes[2].set_ylabel("Z Error [m]", fontsize=12)
axes[2].set_xlabel("Time [s]", fontsize=12)
axes[2].set_ylim(ylim)
axes[2].grid(True)
axes[2].tick_params(axis='both', labelsize=10)

plt.suptitle("Position Estimation Error", fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])  # Leave room for suptitle
plt.show()
