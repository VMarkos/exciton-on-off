function u()
  
format long;



ai=3.041924;
af=0.099668;

x1=(ai-af)/(4*pi);
u1=x1/sqrt(1-x1^2)
Tot1=(ai-af)/(u1*pi)

x2=(ai-af)/(6*pi);
u2=x2/sqrt(1-x2^2)
Tot2=(ai-af)/(u2*pi)

u=0.16:0.001:0.24;
D=size(u);
N=D(2);
T=zeros(D);
%return

for i=1:N

w=sqrt(1+u(i)^2);
ny=u(i)/w;
nz=1/w;
y=u(i)/w;

T3=0:0.00001:0.5*(ai-af)/u(i);
T1=0.5*(ai-af)/u(i)-T3;

s1=sin(w*T1);
c1=cos(w*T1);
s3=sin(w*T3);
c3=cos(w*T3);
A=(1-c3).*(nz+ny^2*(ny-nz)*(1-c1));
B=ny^2*s1+nz^2*s3+ny^2*sin(w*(T3-T1));

T2=2*acot(-B./A);
T2=T2+2*pi*heaviside(-T2);

%plot(T1,T2);
%hold on;
%return

s2=sin(T2);
c2=cos(T2);
s=sin(0.5*T2);
c=cos(0.5*T2);

f=(c.*c3-s.*s3/w).*(c2.*s1-s2.*(1-c1)/w)+(c.*s3/w+s.*(y^2+c3/w^2)).*((1-c2).*(1-c1)/w-s2.*s1)-s/w+c1.*(c.*s3+s.*c3/w);

ay=u(i)*f/w;

e=2*log10(abs(ay));

%plot(T1,e,'k','LineWidth',2);
%hold on;

%axis([0 3 -14 0]);
%set(gca,'fontsize',20);

%x=[0.7 0.8 0.9 1];
%y=[-12 -9 -6 -3 0];
%set(gca,'XTick',x)
%set(gca,'XTickLabel',sprintf('%3.4f|',x))
%set(gca,'YTick',y)
%set(gca,'YTickLabel',sprintf('%+1.2f|',y))
%xlabel('\tau_1','Fontsize',20);
%ylabel('log_{10}(1-F)','Fontsize',20);


[M,J]=min(e)

Tau1=T1(J)
Tau2=T2(J)
Tau3=T3(J)

Time=2*(Tau1+Tau3)+3*Tau2;
T(i)=Time/pi;

end

plot(u,T,'r','LineWidth',2)
hold on;


end

