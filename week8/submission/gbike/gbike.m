clear all;
close all;

Lamda = [3 4];  % Rental request rates at station 1 and 2
lamda = [3 2];  % Return rates at station 1 and 2

r = 10;         % Rental reward
t = 2;          % Transfer cost (per bike)

policy = zeros(21, 21);   % Initial policy: no movement
gam = 0.9;

policystable = false;
count = 0;

while ~policystable
    % Evaluate current policy
    V = policy_evaluation_gbike(policy, Lamda, lamda, r, t, gam);

    % Improve policy
    [policy, policystable] = policy_improvement_gbike(V, policy, Lamda, lamda, r, t, gam);

    count = count + 1;
end

fprintf("Policy converged in %d iterations\n", count);

% Plot results
figure(1);
subplot(2,1,1);
contour(policy, [-5:5]);
title("Optimal Policy (Contour Plot)");

subplot(2,1,2);
surf(V);
title("Value Function Surface");
