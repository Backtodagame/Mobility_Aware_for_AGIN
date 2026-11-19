# Mobility-aware for Air-Ground Integrated Network (AGIN). Phương pháp nhận thức tính di động cho mạng truyền thông tích hợp bầu trời - mặt đất.

# Reference github: 
Repository này có tham khảo code từ link: https://github.com/minhnguyen27823/SAGIN-problem-optimization. Ngoài ra, chúng tôi đã tinh chỉnh một vài hàm để tối ưu việc huấn luyện trên GPU (CUDA). 

Chúng tôi khuyến khích train trên notebook kaggle vì sử dụng được GPU tối đa 12 tiếng / phiên.

This code is adapted from link: https://github.com/minhnguyen27823/SAGIN-problem-optimization. Moreover, we refine some functions for faster training on GPU (CUDA).

We recommend training on kaggle notebook because of utilizing powerful GPU up to 12 hours per session.



# Some oustanding information/ results 
1. Kiến trúc về AGIN (AGIN Architecture)
![Architecture](assets/AGIN%20architecture.png)

2. Tệp train gồm 2 tệp

a. Tệp train chứa nhận thức về bản đồ mây cho UAV: train_with_cloud.py

b. Tệp train không chứa nhận thức về bản đồ mây cho UAV: train_without_cloud.py

3. Biểu đồ phần thưởng qua 2000 episode (Episode Reward)
![Architecture](assets/training_learning_curve.png)

4. Đánh giá mô hình qua việc chạy mô phỏng (Evaluate model via test phase)

a. Clip Demo 

![App Demo](assets/trained_uav_policy.gif)


b. Các kết quả đáng chú ý (Outstanding results)

- Kết quả test
![Architecture](assets/evaluation_metrics.png)

- Tổng RUAV vs CFSO của 3 UAV
![Architecture](assets/total_RUAV_CFSO.png)

- So sánh RUAV và CFSO riêng cho từng UAV
![Architecture](assets/individual_RUAV_CFSO.png)


- So sánh thuật toán với 2 baseline (UAV không nhận thức về bản đồ mây, và không triển khai UAV)
![Architecture](assets/compare_baseline1.png)

![Architecture](assets/compare_baseline2.png)

